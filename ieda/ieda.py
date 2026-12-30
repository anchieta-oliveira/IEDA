# Imports
###############################################################################
import json
import logging
import numpy as np
import pandas as pd
import seaborn as sns
import ieda.core as core
import ieda.checks as checks
from ieda.MOL.PDB import PDB
import matplotlib.pyplot as plt
from collections import defaultdict
import matplotlib.colors as mcolors
from ieda.MOL.selection import Selection
from ieda.QM.MO import MIN_OCCUPATION
from ieda.QM.overlap_matrix import OverlapMatrix
from ieda.QM.overlap_from_molden import overlap_from_molden
###############################################################################

# License
###############################################################################
'''
IEDA
Authors: José de Anchieta de Oliveira Filho
[The Federal University of Rio de Janeiro]
Carlos Chagas Filho Institute of Biophysics
Laboratory for Molecular Modeling and Dynamics
Av. Carlos Chagas Filho 373 - CCS - bloco G1-19,
Cidade Universitária - Rio de Janeiro, RJ, CEP: 21941-902
E-mail address: anchieta.oliveira@biof.ufrj.br
This project is licensed under the MIT License.
'''

# Classes
###############################################################################
class IEDA:
    @staticmethod
    def _color_norm(df:pd.DataFrame) -> mcolors.Normalize:
        """Colour scale centred on zero, or linear when the data has no zero crossing."""
        vmin, vmax = df.min().min(), df.max().max()
        if vmin < 0 < vmax:
            return mcolors.TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
        return mcolors.Normalize(vmin=vmin, vmax=vmax)


    def __init__(self) -> None:
        self.df = pd.DataFrame()
        self.path_ied = ""
        

    def __get_index_homo_lumo(self, MOs):
        for i, mo in enumerate(MOs):
            if mo.occupation == 0:
                logging.info(f"HOMO: {i-1} LUMO: {i}")
                return i-1, i
        return len(MOs)-1, len(MOs)


    def __occupied_coefficients(self, MOs, strict:bool=False) -> tuple:
        """
        Coefficients of the MOs with occupation > MIN_OCCUPATION, weighted by occupation.

        Every such MO is used, whatever its position in the list and its spin.
        Returns (coefficients, occupations): float32 (n_mos, n_ao), weighted as in
        __weight_by_occupation, and float64 (n_mos,) in electrons.
        """
        self.__get_index_homo_lumo(MOs=MOs) # Only for the log, it does not select the MOs
        occupations = np.array([mo.occupation for mo in MOs], dtype=np.float64)
        selected = np.flatnonzero(occupations > MIN_OCCUPATION)
        if selected.size == 0:
            raise ValueError("No molecular orbital with occupation greater than zero.")
        mo_coefficients = np.asarray([MOs[i].coefficients for i in selected], dtype=np.float32)
        return self.__weight_by_occupation(mo_coefficients, occupations[selected], strict), occupations[selected]


    def __weight_by_occupation(self, mo_coefficients:np.ndarray, occupations:np.ndarray, strict:bool=False) -> np.ndarray:
        """
        Scale each MO by sqrt(n_i/2), so that the factor 2 of the kernels becomes n_i.

        mo_coefficients has shape (n_mos, n_ao) and occupations, in electrons, shape (n_mos,).
        The dtype of mo_coefficients is kept and the input is never modified. If all
        scales are exactly 1 (n_i = 2) the input array itself is returned.
        Occupations other than 0 or 2 log a warning, and raise if strict.
        """
        logging.info(f"MOs included: {occupations.size}, sum of occupations (electrons): {occupations.sum():.6f}")

        deviation = np.minimum(np.abs(occupations), np.abs(occupations - 2.0))
        fractional = deviation > 1e-6
        if fractional.any():
            worst = np.argmax(deviation)
            message = (
                f"{np.count_nonzero(fractional)} included MOs have an occupation other than 0 or 2. "
                f"Largest fraction: occupation {occupations[worst]:.8f} "
                f"({deviation[worst]:.8f} away from 0 or 2). Each MO is weighted by its occupation."
            )
            if strict:
                raise checks.IEDACheckError(message)
            logging.warning(message)
        else:
            checks.passed("occupations", f"all {occupations.size} included MOs have an occupation of 0 or 2.")

        scale = np.sqrt(occupations / 2.0).astype(mo_coefficients.dtype)
        if np.all(scale == 1):
            return mo_coefficients
        return mo_coefficients * scale[:, np.newaxis]


    def __arrays_to_nested_dict(self, matrix, ats):
        result = defaultdict(dict)
        for i, at_a in enumerate(ats):
            key_a = int(at_a)
            for j, at_b in enumerate(ats):
                key_b = int(at_b)
                result[key_a][key_b] = float(matrix[i, j])
        return result
    

    def __get_molden_s_matrix(self, molden, Smatrix):
        """
        Return the S matrix given by the user or, if there is none, compute it from the Molden file.

        Molden files differ on whether the contraction coefficients already contain the
        primitive normalisation (xtb does, the Molden convention does not). Atomic orbitals
        are normalised, so the right case is the one with diag(S) = 1.
        """
        matrix = getattr(Smatrix, "matrix", [])
        if len(matrix) > 0:
            return matrix

        hint = "Provide the overlap matrix file (smatrix)."
        if not molden.path:
            raise ValueError(f"Cannot compute the S matrix: the Molden object was not read from a file. {hint}")

        logging.info("S matrix not provided. Calculating it from the Molden file...")
        for include_normalization in (True, False):
            try:
                s_matrix = overlap_from_molden(molden.path, coefficients_include_normalization=include_normalization,
                                               member=getattr(molden, "member", None))
            except ValueError as error:
                raise ValueError(f"Cannot compute the S matrix from '{molden.path}': {error} {hint}") from error
            if np.allclose(np.diag(s_matrix), 1.0, rtol=0, atol=1e-3):
                return s_matrix
        raise ValueError(f"The S matrix computed from '{molden.path}' does not have a unit diagonal. {hint}")


    def __load(self, pdb:PDB, aux, molden, orca_out, Smatrix, strict:bool) -> tuple:
        """
        Read the MOs and S from the given source and check them, against the PDB too.

        Returns (mo_coefficients, occupations, ao_atomindex, s_matrix): float
        (n_mos, n_ao) weighted by sqrt(n_i/2), float64 (n_mos,) in electrons,
        (n_ao,) 1-based atom number of each AO, and float32 (n_ao, n_ao).
        """
        if aux != None:
            ao_atomindex = np.asarray(aux.ao_atomindex)
            checks.check_atoms(pdb, getattr(aux, "atom_el", None), ao_atomindex, strict)
            if aux.ieda_mo_coefficients is not None:
                mo_coefficients = aux.ieda_mo_coefficients
                if len(mo_coefficients) == 0:
                    raise ValueError("No molecular orbital with occupation greater than zero.")
                occupations = getattr(aux, "ieda_mo_occupations", None)
                if occupations is None:
                    checks.suspect("occupations", "the AUX data has no occupations; every MO is taken as doubly occupied.", strict)
                    occupations = np.full(len(mo_coefficients), 2.0)
                else:
                    mo_coefficients = self.__weight_by_occupation(mo_coefficients, occupations, strict)
                s_matrix = aux.ieda_s_matrix
            else:
                mo_coefficients, occupations = self.__occupied_coefficients(aux.get_MOs_objs(), strict)
                s_matrix = aux.get_S_objs(dtype=np.float32).matrix
            checks.check_declared_electrons(occupations.sum(), getattr(aux, "num_electrons", 0), strict)

        elif molden != None:
            ao_atomindex = np.array(molden.get_ao_atomindex())
            atoms = getattr(molden, "atoms", None) or []
            elements = [getattr(atom, "file_atomic_number", 0) or atom.element for atom in atoms]
            checks.check_atoms(pdb, elements, ao_atomindex, strict)
            mo_coefficients, occupations = self.__occupied_coefficients(molden.MOs, strict)

            logging.info(f"Nº AO index: {len(ao_atomindex)}")
            logging.info(f"Nº MOs: {len(molden.MOs[0].coefficients)}")

            s_matrix = self.__get_molden_s_matrix(molden=molden, Smatrix=Smatrix)
            logging.info(f"Matrix S: {len(s_matrix)}")

        elif orca_out != None:
            ao_atomindex = orca_out.ao_atomindex + 1 # ORCA usa índice 0; o código espera 1
            checks.check_atoms(pdb, getattr(orca_out, "atom_el", None), ao_atomindex, strict)
            mo_coefficients, occupations = self.__occupied_coefficients(orca_out.MOs, strict)
            checks.check_declared_electrons(occupations.sum(), getattr(orca_out, "num_electrons", 0), strict)
            s_matrix = orca_out.overlap_matrix

        else:
            raise ValueError("No molecular orbital data: give aux, molden or orca_out.")

        s_matrix = np.asarray(s_matrix, dtype=np.float32, order='C')
        checks.check_shapes(mo_coefficients, s_matrix, ao_atomindex)
        checks.check_unit_diagonal(s_matrix)
        checks.check_orbital_norms(mo_coefficients, occupations, s_matrix, strict)
        return mo_coefficients, occupations, ao_atomindex, s_matrix


    def __selected_atoms(self, selection:str, pdb:PDB) -> np.ndarray:
        """1-based numbers of the atoms of a selection, which must not be empty."""
        data = Selection(selection=selection, mol=pdb).result.data
        if data.size == 0:
            raise ValueError(f"Selection '{selection}' matches no atom of the PDB.")
        return data.inid + 1


    def two_sel(self, sel_a:str, sel_b:str,
                pdb:PDB=PDB, aux=None, 
                molden=None, orca_out=None, 
                Smatrix:OverlapMatrix=OverlapMatrix,
                gpu:bool=False, 
                gpu_id:int = 0,
                strict:bool=False
        ) -> float:
        """
        Calculate the Mulliken intermolecular electron density (IED) between two atom selections.

        sum_i n_i sum_ab C[i,a] C[i,b] S[a,b], with a in the AOs of sel_a, b in the AOs of
        sel_b and n_i the occupation (electrons) of MO i, over every MO with n_i > 1e-8.
        Returns one float, on CPU and GPU.

        The inputs are checked as described in ieda.checks. With strict=True the
        suspicious cases, which otherwise only log a warning, raise IEDACheckError.
        The electron count cannot be checked from two selections; use matrix.
        """
        ats_a = self.__selected_atoms(sel_a, pdb)
        logging.debug(f"Index atoms sel_a '{sel_a}': {', '.join(map(str, ats_a))}")
        ats_b = self.__selected_atoms(sel_b, pdb)
        logging.debug(f"Index atoms sel_b '{sel_b}': {', '.join(map(str, ats_b))}")

        mo_coefficients, _, ao_atomindex, s_matrix = self.__load(pdb, aux, molden, orca_out, Smatrix, strict)

        ao_ids_a = np.flatnonzero(np.isin(ao_atomindex, ats_a)).astype(np.int32)
        ao_ids_b = np.flatnonzero(np.isin(ao_atomindex, ats_b)).astype(np.int32)

        if gpu:
            m = core.intermolecular_eletron_density_two_selection_gpu(ao_ids_a=ao_ids_a, ao_ids_b=ao_ids_b, mo_coefficients=mo_coefficients, s_matrix=s_matrix, gpu_id=gpu_id)
        else:
            m = core.intermolecular_eletron_density_two_selection(ao_ids_a=ao_ids_a, ao_ids_b=ao_ids_b, mo_coefficients=mo_coefficients, s_matrix=s_matrix)
        checks.not_checked("electron count", "two selections do not cover all atom pairs; matrix() checks it.")
        logging.info(f"IED by Mulliken: {m}")
        return m
    

    def matrix(self, pdb:PDB=PDB, aux=None, molden=None, orca_out=None, Smatrix:OverlapMatrix=OverlapMatrix, path_out:str=f"", out_format = "", gpu:bool=False, gpu_id:int = 0, write:bool=False, strict:bool=False, electron_rtol:float=checks.ELECTRON_RTOL) -> np.ndarray:
        """
        Calculate the intermolecular electron density (IED) matrix between atoms in a PDB structure.
        Parameters
        ----------
        pdb : PDB object
            PDB object containing the molecular structure.
        aux : AUX object, optional 
            AUX object containing molecular orbital information. Default is None.
        molden : Molden object, optional
            Molden object containing molecular orbital information. Default is None.
        orca_out : OrcaOutput object, optional
            OrcaOutput object containing molecular orbital information. Default is None.
        Smatrix : OverlapMatrix object, optional
            OverlapMatrix object containing overlap matrix information. Default is an empty OverlapMatrix.
            With molden, an empty matrix is replaced by the one computed from the Molden file.
        path_out : str, optional
            Path to save the output files. Default is an empty string.
        out_format : str, optional
            Output file format, either 'npy' or 'json'. Default is an empty string.
        gpu : bool, optional
            Whether to use GPU acceleration. Default is False.
        gpu_id : int, optional
            GPU device ID to use if GPU acceleration is enabled. Default is 0.
        write : bool, optional
            Whether to write the output files. Default is False.
        strict : bool, optional
            Turn the suspicious cases of ieda.checks, which otherwise only log a
            warning, into IEDACheckError. No file is written then. Default is False.
        electron_rtol : float, optional
            Relative tolerance of sum(matrix) = sum of occupations. Default is 1e-6.
        Returns
        -------
        np.ndarray
            Mulliken IED matrix, sum_m n_m sum_ab C[m,a] C[m,b] S[a,b] over the MOs m with
            occupation n_m > 1e-8 (both spins) and the AOs a of atom i and b of atom j.
            Shape (n_atoms, n_atoms), same for CPU and GPU.
            float32 for float32 MO coefficients, float64 otherwise. The written file is named
            '<path_out>_matrix_IED_mulliken.<out_format>'.
        Raises  
        ------
        ValueError
            If no molecular orbital data source is provided.
        IEDACheckError
            (a ValueError) If a consistency check fails, see ieda.checks: PDB and
            QM output with different atoms, inconsistent shapes or diag(S) != 1;
            with strict=True also any suspicious case.
        Notes
        -----
        This function calculates the intermolecular electron density (IED) matrix using molecular orbital coefficients
        and overlap matrix data from various sources (AUX, Molden, OrcaOutput). It supports optional GPU acceleration
        for the calculations and can output the results in either NumPy binary or JSON format.
        """
        if path_out == "":    
            path_out = pdb.name

        mo_coefficients, occupations, ao_atomindex, s_matrix = self.__load(pdb, aux, molden, orca_out, Smatrix, strict)
        #list_ats = [at.id+1 for at in pdb.atoms]
        list_ats = pdb.data.inid + 1
        
        if gpu:
            # Same precision as the CPU path for the same inputs.
            dtype = np.float32 if mo_coefficients.dtype == np.float32 else np.float64
            ied_matrix = core.matrix_intermolecular_eletron_density_numba_gpu(ats=list_ats, ao_atomindex=ao_atomindex, mo_coefficients=mo_coefficients, s_matrix=s_matrix, dtype=dtype, gpu_id=gpu_id)
        
        else:
            ied_matrix = core.matrix_intermolecular_eletron_density_numba(ats=np.array(list_ats), ao_atomindex=ao_atomindex, mo_coefficients=mo_coefficients, s_matrix=s_matrix)

        checks.check_electron_count(ied_matrix, occupations, bool(np.isin(ao_atomindex, list_ats).all()), strict, electron_rtol)

        if write:
            if out_format == "npy": 
                logging.info(f"{path_out}_matrix_IED_mulliken.npy...")
                np.save(f"{path_out}_matrix_IED_mulliken.npy", ied_matrix)

            elif out_format == "json":
                resultado_m = self.__arrays_to_nested_dict(ied_matrix, list_ats)

                with open(f"{path_out}_matrix_IED_mulliken.json", 'w') as arquivo_m:
                    logging.info(f"Writing .json Mulliken")
                    json.dump(resultado_m, arquivo_m, indent=2)


        return ied_matrix
                

    def __annotate_atom_ranges(self, pdb:PDB, ax=None, marks:list=[]):
        """
        Annotate a group of consecutive yticklabels with a group name.

        Arguments:
        ----------
        pdb : PDB object
            PDB object containing the information about atoms and residues.
        ax : matplotlib.axes object (default None)
            The axis instance to annotate.
        """

        if ax is None:
            ax = plt.gca()

        # Obter os resíduos e seus intervalos de átomos
        residues = []
        last_res = (pdb.data.resseq[0], pdb.data.resnames[0], pdb.data.chainids[0])
        atom_group = [pdb.data.serials[0]]

        for ser, resn, chain, at in zip(pdb.data.resseq[1:], pdb.data.resnames[1:], pdb.data.chainids[1:], pdb.data.serials[1:]):
            current_res = (ser, resn, chain)
            if current_res == last_res:
                atom_group.append(at)
            else:
                residues.append((last_res, atom_group))
                last_res = current_res
                atom_group = [at]

        residues.append((last_res, atom_group))

    # Índices de átomos no eixo Y
        indices_at = pdb.data.serials.tolist()
        ymax = max(indices_at)

        # --- Anotações ---
        for (residue_info, atom_indices) in residues:
            resseq, resname, chain = residue_info
            first_atom_index = atom_indices[0]
            last_atom_index = atom_indices[-1]
            label = f"{resname} {resseq} {chain}"

            # Barras verticais ao lado esquerdo
            ax.plot([-1, -1], [first_atom_index, last_atom_index],
                    color='gray', linewidth=2, clip_on=False)

            # Nome ao lado esquerdo
            ax.annotate(label,
                        xy=(-0.5, (first_atom_index + last_atom_index) / 2),
                        xytext=(-50, 0),
                        textcoords='offset points',
                        ha='right', va='center',
                        fontsize=16, color='black', clip_on=False)

            # Linha horizontal acima dos átomos
            ax.plot([first_atom_index, last_atom_index],
                    [ymax + 2, ymax + 2],
                    color='gray', linewidth=2, clip_on=False)

            # Nome rotacionado acima
            ax.annotate(label,
                        xy=((first_atom_index + last_atom_index) / 2, ymax - 0.5),
                        xytext=(0, -70),
                        textcoords='offset points',
                        ha='center', va='center',
                        fontsize=16, rotation=-90,
                        color='black', clip_on=False)

        # Ajustar limites do gráfico
        ax.set_xlim(left=-1)

        # --- Marcação opcional de resíduos específicos ---
        if len(marks) >= 1:
            for start_idx, end_idx in marks:
                if start_idx - 1 < len(residues) and end_idx - 1 < len(residues):
                    start_atoms = residues[start_idx - 1][1]
                    end_atoms = residues[end_idx - 1][1]
                    xy = (float(end_atoms[0]), float(start_atoms[0]))
                    height = float(len(start_atoms))
                    width = float(len(end_atoms))

                    ax.add_patch(Rectangle( # type: ignore
                        xy=xy, height=height, width=width,
                        fill=False, edgecolor='red', lw=2, alpha=.9
                    ))

        plt.draw()


    def __annotate_residue(self, pdb:PDB, ax=None, marks:list=[]):
        """
        Annotate a group of consecutive yticklabels with a group name.

        Arguments:
        ----------
        pdb : PDB object
            PDB object containing the information about atoms and residues.
        ax : matplotlib.axes object (default None)
            The axis instance to annotate.
        """

        if ax is None:
            ax = plt.gca()
            
        if len(marks) >=1:
            from matplotlib.patches import Rectangle        
            for mark in marks:
                xy = (float(mark[1]), float(mark[0]))
                
                height = 1
                width = 1
                # Add a rectangle patch to highlight the residue
                ax.add_patch(Rectangle(xy=xy, height=height, width=width, fill=False, edgecolor='red', lw=1, alpha=.9))
                
        plt.draw()


    def __transform_data_by_residue(self, df: pd.DataFrame, pdb):
        atom_to_residue = {
            at: (ser, resn, chain)
            for at, ser, resn, chain in zip(pdb.data.inid, pdb.data.resseq, pdb.data.resnames, pdb.data.chainids)
        }
        
        residue_data = defaultdict(lambda: defaultdict(float))

        for atom_index, atom_interactions in df.items():
            residue_1 = atom_to_residue.get(int(atom_index))
            if residue_1:
                residue_key_1 = f"{residue_1[1]} {residue_1[0]} {residue_1[2]}"
                for interacting_atom_index, value in atom_interactions.items():
                    residue_2 = atom_to_residue.get(int(interacting_atom_index))
                    if residue_2:
                        residue_key_2 = f"{residue_2[1]} {residue_2[0]} {residue_2[2]}"
                        residue_data[residue_key_1][residue_key_2] += value

        residue_df = pd.DataFrame(residue_data).T.fillna(0.0)
        return residue_df


    def __replace_none_with_zero(self, obj):
        if isinstance(obj, dict):
            return {k: self.__replace_none_with_zero(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.__replace_none_with_zero(elem) for elem in obj]
        elif obj is None:
            return 0
        else:
            return obj


    def plot_heatmap(self, df:pd.DataFrame, norm:str="No", savefig:bool=True, plot:bool=False, annotate_res:bool=False, 
                          pdb:PDB=PDB, marks:list=[], figsize=(39, 36), per_residue:bool=False, intramol:bool=True, cmap:str="Blues",
                          pep_bond:bool=True, nucleic_bond:bool=True, intrachain:bool=True, figname:str=""
                          ):
        """
        Plot heatmap from a DataFrame.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the data to plot.
        norm : str, optional
            Normalization type. Default is "No".
        savefig : bool, optional
            Whether to save the figure. Default is True.
        plot : bool, optional
            Whether to display the plot. Default is False.
        annotate_res : bool, optional
            Whether to annotate residues. Default is False.
        pdb : PDB object, optional
            PDB object for residue information. Default is an empty PDB.
        marks : list, optional
            List of residue ranges to mark. Default is an empty list.
        figsize : tuple, optional
            Figure size. Default is (39, 36).
        per_residue : bool, optional
            Whether to aggregate data per residue. Default is False.
        intramol : bool, optional
            Whether to include intramolecular interactions. Default is True.
        pep_bond : bool, optional
            Whether to include peptide bond interactions. Default is True.
        nucleic_bond : bool, optional  
            Whether to include nucleic bond interactions. Default is True.
        intrachain : bool, optional
            Whether to include intrachain interactions. Default is True.
        figname : str, optional
            Filename to save the figure. Default is an empty string.
        cmap : str, optional
            Colormap for the heatmap. Default is "Blues".
        Returns
        -------
            None
        Notes
        -----
        This function plots a heatmap from the provided DataFrame, with options for normalization,
        residue annotation, and saving the figure.
        """

        df.columns = df.columns.astype(int)
        df.index =  df.index.astype(int)

        if not intramol:
            df = self.intramol_remove(df=df, pdb=pdb)

        if not pep_bond:
            df = self.remove_pep_bond(df=df, pdb=pdb)
        
        if not nucleic_bond:
            logging.debug("Removing nucleic bond.")
            df = self.remove_nucleic_bond(df=df, pdb=pdb)
        
        if not intrachain:
            logging.debug("Removing intrachain.")
            df = self.remove_intrachain(df=df, pdb=pdb)        
        
        if per_residue:
            df = self.__transform_data_by_residue(df=df, pdb=pdb)
            #df = df.applymap(lambda x: 0 if x >= 0 else x)
            #df = df * -1
            #df = ((df - np.min(df)) / (np.max(df) - np.min(df)))

        if norm != "No":
            df = self.normalize_dataframe(df=df, type_norm=norm)
        
        sns.set_theme()
        sns.set_theme("poster")
        f, ax = plt.subplots(figsize=figsize)
        norm = self._color_norm(df)
        sns.heatmap(df, annot=False, linewidths=.5, ax=ax, cmap=cmap, norm=norm)

        if annotate_res and not per_residue:
            self.__annotate_atom_ranges(pdb=pdb, ax=ax, marks=marks)
        
        elif annotate_res and per_residue:
            self.__annotate_residue(pdb=pdb, ax=ax, marks=marks)

        plt.tight_layout()
        if savefig:
            if figname == "":
                plt.savefig(f"{self.path_ied.split('.')[-2]}_heatmap.png")
            else:
                plt.savefig(figname)

        if plot:
            plt.show()
        
        plt.close()


    def plot_multiple_heatmaps(self, dfs:list, residue_names:list, ncols:int=3, figsize:tuple=(15, 5),  dpi:int=200, plot:bool=False, savefig:bool=True, figname:str="",cmap:str="Blues", **kwargs):
        """
        Plot multiple heatmaps in a grid layout.
        Parameters
        ----------
        dfs : list of pd.DataFrame
            List of DataFrames to plot.
        residue_names : list of str
            List of residue names corresponding to each DataFrame.
        ncols : int, optional
            Number of columns in the grid. Default is 3.
        figsize : tuple, optional
            Figure size. Default is (15, 5).
        dpi : int, optional
            Dots per inch for the figure. Default is 200.
        plot : bool, optional
            Whether to display the plot. Default is False.
        savefig : bool, optional
            Whether to save the figure. Default is True.
        figname : str, optional
            Filename to save the figure. Default is an empty string.
        cmap : str, optional
            Colormap for the heatmaps. Default is "Blues".
        **kwargs : additional keyword arguments
            Additional arguments to pass to plt.subplots().
        Returns
        -------
            None
        Notes
        -----
        This function plots multiple heatmaps in a grid layout, allowing for customization of the layout and
        appearance of the plots.
        """
        num_plots = len(dfs)
        if num_plots == 0:
            logging.warning("No residue to plot: none is above the cutoff.")
            return
        nrows = (num_plots - 1) // ncols + 1
        
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharey='row', dpi=dpi, squeeze=False, **kwargs)
        
        for i, (df, residue_name) in enumerate(zip(dfs, residue_names)):
            row = i // ncols
            col = i % ncols
            ax = axes[row, col]
            sns.color_palette("Blues", as_cmap=True)
            sns.heatmap(df, annot=False, linewidths=.5, ax=ax, cmap=cmap)
            ax.set_title(residue_name)
            ax.set_ylabel('')

        #plt.tight_layout()
        
        cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])  # Posição da barra de cores
        fig.colorbar(axes[0, 0].collections[0], cax=cbar_ax)
        plt.tight_layout(rect=[0, 0, 0.9, 1])
        
        if savefig:
            if figname == "":
                plt.savefig(f"{self.path_ied.split('.')[-2]}_heatmap.png")
            else:
                plt.savefig(figname)
        if plot:
            plt.show()
            
        plt.close()


    def plot_heatmap_ref(self, df:pd.DataFrame, ref:str, ref_b:str="all", norm:str="No", savefig:bool=True, 
                              plot:bool=False, pdb:PDB=PDB, figsize=(39, 36), ncols=3, cutoff:float=.0, intramol:bool=True, 
                              pep_bond:bool=False, nucleic_bond:bool=True, intrachain:bool=True, figname:str="", multi_file:bool=False, cmap:str="bwr_r"
                              ):
        """
        Plot heatmaps for residues based on a reference selection.
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the data to plot.
        ref : str
            Reference selection for rows.
        ref_b : str, optional
            Reference selection for columns. Default is "all".
        norm : str, optional
            Normalization type. Default is "No".
        savefig : bool, optional
            Whether to save the figure. Default is True.
        plot : bool, optional
            Whether to display the plot. Default is False.
        pdb : PDB object, optional
            PDB object for residue information. Default is an empty PDB.
        figsize : tuple, optional
            Figure size. Default is (39, 36).
        ncols : int, optional
            Number of columns in the grid. Default is 3.
        cutoff : float, optional
            Residues with |net IED| > cutoff, in electrons, are plotted. Negative values are kept.
            Default is 0.0.
        intramol : bool, optional
            Whether to include intramolecular interactions. Default is True.
        pep_bond : bool, optional
            Whether to include peptide bond interactions. Default is False.
        nucleic_bond : bool, optional
            Whether to include nucleic bond interactions. Default is True.
        intrachain : bool, optional
            Whether to include intrachain interactions. Default is True.
        figname : str, optional
            Filename to save the figure. Default is an empty string.
        multi_file : bool, optional
            Whether to save multiple files. Default is False.
        cmap : str, optional
            Colormap for the heatmaps. Default is "Blues".
        Returns
        -------
            None
        Notes
        -----
        This function plots heatmaps for residues based on a reference selection, with options for normalization,
        residue inclusion based on a cutoff, and saving the figures in multiple files.
        """
        if norm != "No":
            df = self.normalize_dataframe(df=df,type_norm=norm)

        if not intramol:
            logging.debug("Removing intramolecular interactions.")
            df = self.intramol_remove(df=df, pdb=pdb)

        if not pep_bond:
            logging.debug("Removing peptide bond.")
            df = self.remove_pep_bond(df=df, pdb=pdb)

        if not nucleic_bond:
            logging.debug("Removing nucleic bond.")
            df = self.remove_nucleic_bond(df=df, pdb=pdb)
        
        if not intrachain:
            logging.debug("Removing intrachain.")
            df = self.remove_intrachain(df=df, pdb=pdb)     


        sel = Selection(selection=ref, mol=pdb)
        selb = Selection(selection=ref_b, mol=pdb)
        at_ids = sel.result.data.inid
        df = df.iloc[at_ids, :] 
        dfs = []
        res_names = []
        
        df.index = [f"{serial}:{name}" for serial, name in zip(sel.result.data.serials, sel.result.data.names)]

        for res in np.unique(selb.result.data.resinid):
            at_ids_res = np.where(selb.result.data.resinid == res)[0]
            df_temp = df.iloc[:, selb.result.data.inid[at_ids_res]] # at_ids_res are positions in selb, not in df
            df_temp.columns = [f"{serial}:{name}" for serial, name in zip(selb.result.data.serials[at_ids_res], selb.result.data.names[at_ids_res])]
            if abs(df_temp.values.sum()) > cutoff: # The IED is signed
                dfs.append(df_temp.copy())
                res_names.append(f"{selb.result.data.resnames[at_ids_res][0]} {selb.result.data.resseq[at_ids_res][0]} {selb.result.data.chainids[at_ids_res][0]}")

        logging.info(f"{len(res_names)} residues IED...")
        if multi_file:
            for df, name in zip(dfs, res_names):
                sns.set_theme("poster")
                f, ax = plt.subplots(figsize=figsize)
                #norm = mcolors.PowerNorm(gamma=1, vmin=df.min().min(), vmax=df.max().max())
                norm = self._color_norm(df)
                sns.heatmap(df, annot=False, linewidths=.5, ax=ax, cmap=cmap, cbar=True,  norm=norm)
                ax.set_title(name)
                ax.set_ylabel(ref)
                if figname == "":
                    plt.savefig(f"{'_'.join(name.split())}_heatmap.png")
                else:
                    plt.savefig(figname+"_"+name+"_heatmap.png")
        else: 
            self.plot_multiple_heatmaps(dfs, res_names, savefig=savefig, plot=plot, ncols=ncols, figsize=figsize, figname=figname)


    def read_json_to_df(self, path:str) -> pd.DataFrame:
        """
        Parses a JSON file and converts it to a pandas DataFrame.
        Parameters
        ----------
        path : str
            Path to the JSON file.
        Returns
        -------
        pd.DataFrame
            DataFrame containing the data from the JSON file.
        Notes
        -----
        The JSON file should contain a nested dictionary structure where the outer keys represent row indices
        and the inner keys represent column indices. The values are the data points for the DataFrame.
        The DataFrame will have integer indices and columns, corresponding to the atom indices.
        The DataFrame will be stored in the `self.df` attribute.
        The path to the JSON file will be stored in the `self.path_ied` attribute.
        Example
        -------
        >>> ied = IED()
        >>> df = ied.read_json_to_df("path/to/matrix.json")  
        >>> print(df.shape)
        (100, 100)
        >>> print(df.head())
           0         1         2         3         4
        0  0.0       0.1       0.2       0.3       0.4
        1  0.1       0.0       0.5       0.6       0.7
        2  0.2       0.5       0.0       0.8       0.9
        3  0.3       0.6       0.8       0.0       1.0
        4  0.4       0.7       0.9       1.0       0.0  
        """
        self.path_ied = path
        with open(path, 'r') as arquivo:
            resultado = json.load(arquivo)

        resultado = self.__replace_none_with_zero(resultado)
        df = pd.DataFrame(resultado)
        self.json = resultado
        self.df = df
        return df
    

    def read_npy_to_df(self, path: str) -> pd.DataFrame:
        """
        Reads a numpy file and converts it to a pandas DataFrame.  
        Parameters
        ----------
        path : str
            Path to the numpy file.
        Returns
        -------
        pd.DataFrame
            DataFrame containing the data from the numpy file.
        Raises
        ------
        ValueError
            If the loaded matrix is not 2D.
        Notes
        -----
        The numpy file should contain a 2D matrix. If the matrix is not 2D, a ValueError will be raised.
        The DataFrame will have the same shape as the loaded matrix.
        The DataFrame will have integer indices and columns, corresponding to the atom indices.
        The DataFrame will be stored in the `self.df` attribute.
        The path to the numpy file will be stored in the `self.path_npy` attribute.
        Example
        -------
        >>> ieda = IEDA()
        >>> df = ied.read_npy_to_df("path/to/matrix.npy")  
        >>> print(df.shape)
        (100, 100)
        >>> print(df.head())
           0         1         2         3         4
        0  0.0       0.1       0.2       0.3       0.4
        1  0.1       0.0       0.5       0.6       0.7
        2  0.2       0.5       0.0       0.8       0.9
        3  0.3       0.6       0.8       0.0       1.0
        4  0.4       0.7       0.9       1.0       0.0
        """

        self.path_ied = path
        matriz = np.load(path) 

        if matriz.ndim != 2:
            logging.error(f"The loaded matrix has shape {matriz.shape}, which is not 2D.")
            raise ValueError(f"The matrix must be 2D, but it has shape {matriz.shape}")

        df = pd.DataFrame(matriz)
        self.df = df
        return df
    

    def normalize_dataframe(self, df: pd.DataFrame, type_norm: str = "MinMaxLog") -> pd.DataFrame:
        """
        Normalize the values in a DataFrame using the specified normalization method.
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to be normalized.
        type_norm : str, optional
            Type of normalization to apply. Options are "MinMaxLog" and "MinMax". Default is "MinMaxLog".
        Returns
        -------
        pd.DataFrame
            Normalized DataFrame.
        Notes
        -----
        The "MinMaxLog" normalization applies a logarithmic transformation followed by min-max scaling.
        It is undefined for negative values, and the IED is signed: ValueError is raised if there is one.
        The "MinMax" normalization applies min-max scaling directly to the data.
        If the minimum and maximum values are equal, the DataFrame is filled with zeros to avoid division by zero.
        Example
        -------
        >>> ied = IED()
        >>> df = pd.DataFrame([[1, 2], [3, 4]])
        >>> normalized_df = ied.normalize_dataframe(df, type_norm="MinMaxLog")
        """
        df = df.copy()

        if type_norm == "MinMaxLog":
            negative = df.values < 0
            if negative.any():
                raise ValueError(
                    f"MinMaxLog takes a logarithm and cannot be applied to negative values: "
                    f"{np.count_nonzero(negative)} values are negative (minimum {df.values[negative].min():.3e}). "
                    "The IED is signed: use norm='MinMax' (linear) or norm='No'."
                )
            # log do DF inteiro
            x = np.log(df.values + 1e-10)

            min_val = x.min()
            max_val = x.max()

            if min_val == max_val:
                df[:] = 0.0
            else:
                df[:] = (x - min_val) / (max_val - min_val)

            return df

        elif type_norm == "MinMax":
            x = df.values

            min_val = x.min()
            max_val = x.max()

            if min_val == max_val:
                df[:] = 0.0
            else:
                df[:] = (x - min_val) / (max_val - min_val)

            return df

        else:
            return df

    
    def intramol_remove(self, df:pd.DataFrame, pdb:PDB) -> pd.DataFrame:
        """ Remove intramolecular interactions from the dataframe.
        This function sets the values of the dataframe to 0 for all pairs of atoms that belong to the same residue.

		Parameters
		----------
            df : pd.DataFrame
                DataFrame containing the interaction values.
            
            pdb :PDB 
                PDB object containing the structure information.
        Returns
		-------
            pd.DataFrame
                DataFrame with intramolecular interactions removed.
        """
        df_values = df.values.copy()  
        resinid = pdb.data.resinid
        inid = pdb.data.inid

        for res in np.unique(resinid):
            idx = inid[resinid == res]

            df_values[np.ix_(idx, idx)] = 0


        df.iloc[:, :] = df_values

        return df
    

    def __zero_consecutive_residues(self, values:np.ndarray, data:np.recarray) -> None:
        """
        Set to 0, in place, the pairs between residues n and n+1 of the same chain.

        Chains are told apart by the chain column of the PDB only: two strands or
        proteins with the same chain identifier are treated as one chain.
        """
        for chain in np.unique(data.chainids):
            in_chain = data.chainids == chain
            resseq, inid = data.resseq[in_chain], data.inid[in_chain]
            numbers = np.unique(resseq)
            for number in numbers[:-1][np.diff(numbers) == 1]:
                idx_res, idx_next = inid[resseq == number], inid[resseq == number + 1]
                values[np.ix_(idx_res, idx_next)] = 0
                values[np.ix_(idx_next, idx_res)] = 0


    def remove_pep_bond(self, df:pd.DataFrame, pdb:PDB) -> pd.DataFrame:
        """Remove peptide bonds from the dataframe.
        This function sets the values of the dataframe to 0 for all pairs of atoms that belong to consecutive residues in the protein chain.

        Parameters
        ----------
            df : pd.DataFrame
                DataFrame containing the interaction values.
            pdb : PDB
                PDB object containing the structure information.
        Returns
        -------
            pd.DataFrame
                DataFrame with peptide bonds removed.
        """
        pro = Selection(selection="protein", mol=pdb).result
        
        if pro.data.size == 0:
            return df
        
        df_values = df.values.copy() 

        self.__zero_consecutive_residues(df_values, pro.data)

        df.iloc[:, :] = df_values
        return df


    def remove_nucleic_bond(self, df: pd.DataFrame, pdb: PDB) -> pd.DataFrame:
        """
        Remove bonds between consecutive nucleotides (phosphodiester bonds)
        from the interaction DataFrame.
        Parameters
        ----------
            df : pd.DataFrame
                DataFrame containing the interaction values.
            pdb : PDB
                PDB object containing the structure information.
        Returns
        -------
            pd.DataFrame
                DataFrame with nucleic bonds removed.
        """
        nuc = Selection(selection="nucleic", mol=pdb).result

        if nuc.data.size == 0:
            return df
        
        df_values = df.values.copy() 
        self.__zero_consecutive_residues(df_values, nuc.data)

        df.iloc[:, :] = df_values
        
        return df
    
    def remove_intrachain(self, df:pd.DataFrame, pdb:PDB) -> pd.DataFrame:
        """ Remove intramolecular interactions from the dataframe.
        This function sets the values of the dataframe to 0 for all pairs of atoms that belong to the same chain.
        
        Parameters
        ----------
            df : pd.DataFrame
                DataFrame containing the interaction values.
            pdb :PDB
                PDB object containing the structure information.
        Returns
        -------
            pd.DataFrame
                DataFrame with intramolecular interactions removed.
        """
        chains = np.unique(pdb.data.chainids)
        df_values = df.values.copy()

        for chain in chains:
            sel_chain = Selection(selection=f"chain {chain}", mol=pdb).result
            ids_chain = sel_chain.data.inid

            # usa indexação matricial para zerar tudo de uma vez
            df_values[np.ix_(ids_chain, ids_chain)] = 0

        # reatribui os valores modificados
        df.iloc[:, :] = df_values
        return df
    

    def map_3D(self, pdb:PDB, df:pd.DataFrame, path_pdbout:str="./3D_map.pdb", sel:str="all", intramol:bool=False, pep_bond:bool=False, nucleic_bond:bool=False, intrachain:bool=True, norm:str="No", write:bool=False) -> PDB:
        """
        Map interaction data onto a PDB structure as B-factors.
        Parameters
        ----------
            pdb : PDB
                PDB object containing the structure information.
            df : pd.DataFrame
                DataFrame containing the interaction values.
            path_pdbout : str, optional
                Path to save the output PDB file. Default is "./3D_map.pdb".
            sel : str, optional
                Selection string to specify which atoms to map. Default is "all".
            intramol : bool, optional
                Whether to include intramolecular interactions. Default is False.
            pep_bond : bool, optional
                Whether to include peptide bond interactions. Default is False.
            nucleic_bond : bool, optional
                Whether to include nucleic bond interactions. Default is False.
            intrachain : bool, optional
                Whether to include intrachain interactions. Default is True.
            norm : str, optional
                Normalization type. Default is "No".
            write : bool, optional
                Whether to write the output PDB file. Default is False.
        Returns
        -------
            PDB
                PDB object with mapped B-factors.
        Notes
        -----
        This function maps interaction data from a DataFrame onto a PDB structure by setting the B-factors
        of the atoms based on the interaction values. It allows for various filtering options and normalization.
        """
        pdb_map = pdb.__copy__()
        
        pdb_map.data.bfactors = np.zeros(pdb.data.size)

        df.columns = df.columns.astype(int)
        df.index =  df.index.astype(int)

        if not intramol:
            logging.debug("Removing intramol.")
            df = self.intramol_remove(df=df, pdb=pdb)

        if not pep_bond:
            logging.debug("Removing pepitid bond.")
            df = self.remove_pep_bond(df=df, pdb=pdb)

        if not nucleic_bond:
            logging.debug("Removing nucleic bond.")
            df = self.remove_nucleic_bond(df=df, pdb=pdb)
        
        if not intrachain:
            logging.debug("Removing intrachain.")
            df = self.remove_intrachain(df=df, pdb=pdb)


        if sel == "all":
            row_sums = df.sum(axis=1)

            for i, _ in enumerate(pdb_map.data.bfactors):
                pdb_map.data.bfactors[i] = row_sums.iloc[i] - df.iloc[i, i]

            if norm != "No":
                pdb_map.data.bfactors = self.normalize_dataframe(df=pd.DataFrame(pdb_map.data.bfactors), type_norm=norm)[0].to_numpy()

        elif sel != "all":
            sel_pdb = Selection(selection=sel, mol=pdb).result
            ids_sel = sel_pdb.data.inid

            row_sums = df.sum(axis=1)
           
            for i in pdb_map.data.inid:
                if i in ids_sel:
                    pdb_map.data.bfactors[i] = row_sums.iloc[i] - df.iloc[i, i]

            if norm != "No":
                pdb_map.data.bfactors = self.normalize_dataframe(df=pd.DataFrame(pdb_map.data.bfactors), type_norm=norm)[0].to_numpy()

            logging.info(f"Writing PDB file {path_pdbout}.")        
        
        if write:
            pdb_map.write(path=path_pdbout)
            #pdb_map.show()
        return pdb_map


    def radial_distribution(self, sel:str, pdb:PDB, df:pd.DataFrame, path_out:str="./IED_radial_distribution.json", selb:str = "all", 
                               dis_max:float=20.0, intramol:bool=True, pep_bond:bool=True, line:bool=True, plot:bool=False, savefig:bool=True, intrachain:bool=False,
                               min_abs_ied:float=1e-5
                                ):
        """Radial distribution of IED around a selection of atoms.

        Parameters
        ----------
            sel : str
                Selection string to select the atoms of interest.
            pdb : PDB
                PDB object containing the structure information.
            df : pd.DataFrame
                DataFrame containing the IED values between atom pairs.
            path_out : str, optional
                Path to save the output JSON file (default is "./IED_radial_distribution.json").
            dis_max : float, optional
                Maximum distance to consider for the radial distribution (default is 20.0).
            remove_intramol : bool, optional
                Whether to remove intramolecular interactions (default is True).
            remove_pep_bond : bool, optional
                Whether to remove peptide bond interactions (default is True).
            min_abs_ied : float, optional
                Pairs with |IED| <= min_abs_ied (electrons) are left out. Default is 1e-5.
        Returns
        -------
            None
        Notes
        ----- 
            The output JSON file will contain a list of dictionaries, each with the keys distance, IED, and atoms (atomid:atom name:resname:).
            A scatter plot of the radial distribution will be saved as a PNG file with the same name as the JSON file.

            The IED is signed and pairs are filtered by |IED|, so negative values are kept.
            (Changed: before, only values > 1e-4 were kept, which dropped every negative one.)
            If there are negative values, line=True draws the signed sum of IED per
            distance bin instead of the density histogram and curve, which are undefined.
        """
        
        sel_ids = Selection(selection=sel, mol=pdb).result.data.inid
        selb_ids = Selection(selection=selb, mol=pdb).result.data.inid
        dis_mat = pdb.get_distance_matrix()
        
        if not intramol: 
            df = self.intramol_remove(df=df, pdb=pdb)
            logging.debug("Removing intramol.")

        if not pep_bond:
            df = self.remove_pep_bond(df=df, pdb=pdb)
            logging.debug("Removing pep bond.")
        
        if not intrachain:
            df = self.remove_intrachain(df=df, pdb=pdb)
            logging.info("Removing intrachain.")
            

        distances = []
        ieds = []
        ied_atoms = []

        for i in sel_ids:
            for j in selb_ids:
                if i == j:
                    continue
                dist = dis_mat[i, j]
                if dist <= dis_max and abs(df.iloc[i, j]) > min_abs_ied:
                    distances.append(dist)
                    ieds.append(df.iloc[i, j])
                    ied_atoms.append((f"{pdb.data.serials[i]}:{pdb.data.names[i]}:{pdb.data.resnames[i]} - {pdb.data.serials[j]}:{pdb.data.names[j]}:{pdb.data.resnames[j]}"))

        
        n_negative = sum(1 for value in ieds if value < 0)
        logging.info(f"Radial distribution: {len(ieds)} pairs with |IED| > {min_abs_ied:g} within {dis_max:g} A, {n_negative} negative.")

        data = [{"distance": float(d), "ied": float(i), 'atoms': at} for d, i, at in zip(distances, ieds, ied_atoms)]
        data = sorted(data, key=lambda x: x['distance'])

        with open(path_out, "w") as f:
            json.dump(data, f, indent=2)

        # Plotar
        sns.set(style="whitegrid")
        plt.figure(figsize=(8, 6))

        # Scatter dos pontos reais
        sns.set_palette(["#DD8452", "#4C72B0" ])
        if line and n_negative:
            logging.info("Negative IED values: drawing the signed sum of IED per distance bin, without density curve.")
            plt.hist(distances, weights=ieds, bins=50, alpha=0.3)
        elif line:
            sns.histplot(x=distances, weights=ieds, bins=50, stat="density", kde=True, alpha=0.3)

        sns.scatterplot(x=distances, y=ieds, s=10)
        #sns.kdeplot(x=distances, color="red", linewidth=2, label="KDE")



        plt.xlabel("Distance (Å)")
        plt.ylabel("Int")
        plt.title("Radial Distribution of IED")
        plt.legend()
        plt.tight_layout()

        if savefig:
            plt.savefig(path_out.replace(".json", ".png"), dpi=300)

        if plot:
            plt.show()

        plt.close()
        logging.info(f"Radial distribution saved to {path_out} and plot saved as {path_out.replace('.json', '.png')}")
