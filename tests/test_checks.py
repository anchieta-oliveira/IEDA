"""
Consistency checks of ieda.checks and the fixes that go with them.

Every check has a case it must catch. Suspicious cases only warn, unless strict=True.
The data is synthetic: MOs with C S C^T = 1 (rows of C are MOs), S with unit diagonal.
"""
import json
import logging
import zipfile
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest
from numba import cuda

import ieda.checks as checks
import ieda.core as core
from ieda.checks import IEDACheckError
from ieda.ieda import IEDA
from ieda.MOL.PDB import PDB
from ieda.pipeline import Pipeline
from ieda.QM.aux import AUX
from ieda.QM.density_matrix import DensityMatrix
from ieda.QM.MO import MO
from ieda.QM.molden import Molden
from ieda.QM.orca_out import OrcaOut
from ieda.QM.overlap_from_molden import overlap_from_molden
from ieda.QM.overlap_matrix import OverlapMatrix

matplotlib.use("Agg")

GPU = [False, pytest.param(True, marks=pytest.mark.skipif(not cuda.is_available(), reason="no CUDA device available"))]
BENCH = Path(__file__).parents[1] / "benchmarks" / "2LUF"
ELEMENTS = ("C", "H", "O")
AO_ATOMINDEX = np.array([1, 1, 2, 3, 3, 3], dtype=np.int32)
SEL = {"sel_a": "chain A", "sel_b": "chain B"}


# Data
###############################################################################
def make_system(n_mos=6, seed=3):
    """(n_mos, 6) coefficients with C S C^T = 1 and a positive definite S with unit diagonal."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-0.15, 0.15, (6, 6))
    s = (noise + noise.T) / 2
    np.fill_diagonal(s, 1.0)
    coefficients = np.linalg.inv(np.linalg.cholesky(s))  # L^-1 S L^-T = 1
    return coefficients[:n_mos].copy(), s


def make_pdb(tmp_path, elements=ELEMENTS, name="three.pdb"):
    lines = [f"ATOM  {i + 1:5d}  X{i:<2d} ALA {'A' if i == 0 else 'B'}   1    {1.5 * i:8.3f}{0.0:8.3f}{0.0:8.3f}"
             f"  1.00  0.00          {element:>2s}\n" for i, element in enumerate(elements)]
    path = tmp_path / name
    path.write_text("".join(lines) + "END\n")
    return PDB(str(path))


def make_molden(coefficients, occupations, elements=ELEMENTS):
    mos = []
    for i, (row, n) in enumerate(zip(coefficients, occupations)):
        mo = MO(id=i + 1, occupation=n, spin="Alpha")
        mo.coefficients = row.tolist()
        mos.append(mo)
    atoms = None if elements is None else [SimpleNamespace(element=e) for e in elements]
    return SimpleNamespace(MOs=mos, atoms=atoms, get_ao_atomindex=lambda: AO_ATOMINDEX.tolist())


def make_input(n_mos=6, occupations=None, elements=ELEMENTS, coefficients=None, s=None):
    """Keyword arguments of IEDA.matrix and IEDA.two_sel."""
    good_c, good_s = make_system(n_mos)
    coefficients = good_c if coefficients is None else coefficients
    s = good_s if s is None else s
    occupations = [2.0] * len(coefficients) if occupations is None else occupations
    return {"molden": make_molden(coefficients, occupations, elements), "Smatrix": SimpleNamespace(matrix=s)}


def run(method, pdb, **kwargs):
    selections = SEL if method == "two_sel" else {}
    return getattr(IEDA(), method)(pdb=pdb, **selections, **kwargs)


def warnings_of(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# A consistent calculation
###############################################################################
@pytest.mark.parametrize("gpu", GPU)
def test_consistent_data_passes_strict_and_logs_every_check(tmp_path, caplog, gpu):
    with caplog.at_level(logging.INFO):
        matrix = run("matrix", make_pdb(tmp_path), strict=True, gpu=gpu, **make_input())

    assert matrix.sum(dtype=np.float64) == pytest.approx(12.0, rel=1e-6)
    assert not warnings_of(caplog)
    for name in ("atoms", "elements", "occupations", "shapes", "S diagonal", "MO normalisation", "electron count"):
        assert f"IEDA check [{name}] OK: " in caplog.text
    assert "sum of occupations = 12.0000000 e" in caplog.text


def test_two_sel_says_that_the_electron_count_is_not_checked(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        run("two_sel", make_pdb(tmp_path), strict=True, **make_input())
    assert "IEDA check [electron count] NOT CHECKED" in caplog.text


# PDB against the QM output: always an error
###############################################################################
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("method", ["matrix", "two_sel"])
def test_different_number_of_atoms_raises(tmp_path, method, strict):
    pdb = make_pdb(tmp_path, ELEMENTS + ("H",))
    with pytest.raises(IEDACheckError, match="PDB has 4 atoms and the QM output has 3"):
        run(method, pdb, strict=strict, **make_input())


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("method", ["matrix", "two_sel"])
def test_different_element_raises_with_the_first_position(tmp_path, method, strict):
    pdb = make_pdb(tmp_path, ("C", "O", "H"))  # atoms 2 and 3 exchanged
    with pytest.raises(IEDACheckError, match=r"atom 2: O in the PDB .*, H in the QM output"):
        run(method, pdb, strict=strict, **make_input())


def test_atom_numbers_of_the_pdb_that_do_not_start_at_zero(tmp_path):
    """The calculation maps AOs through data.inid, not through the row of the atom."""
    pdb = make_pdb(tmp_path)
    pdb.data.inid = pdb.data.inid + 1
    with pytest.raises(IEDACheckError, match=r"data.inid\) must be 0 to 2"):
        run("matrix", pdb, **make_input())


def test_elements_are_compared_through_the_atom_numbers(tmp_path):
    pdb = make_pdb(tmp_path, ("O", "H", "C"))  # rows reversed, numbers kept
    pdb.data.inid = np.array([2, 1, 0])
    run("two_sel", pdb, strict=True, **make_input())
    pdb.data.inid = np.array([0, 1, 2])
    with pytest.raises(IEDACheckError, match="atom 1: O in the PDB"):
        run("two_sel", pdb, **make_input())


def test_absent_declared_electron_count_is_logged(caplog):
    with caplog.at_level(logging.INFO):
        checks.check_declared_electrons(4.0, 0, strict=True)
    assert "IEDA check [declared electrons] NOT CHECKED" in caplog.text


def test_aos_on_more_atoms_than_the_pdb_raises(tmp_path):
    with pytest.raises(IEDACheckError, match="PDB has 2 atoms and the QM output has 3"):
        run("matrix", make_pdb(tmp_path, ("C", "H")), **make_input(elements=None))


def test_element_case_is_ignored(tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        run("matrix", make_pdb(tmp_path, ("CL", "D", "o")), strict=True, **make_input(elements=("Cl", "H1", "O")))
    assert "IEDA check [elements] OK" in caplog.text


@pytest.mark.parametrize("pdb_elements, qm_elements, message", [
    (("C", "", "O"), ELEMENTS, "1 of 3 atoms could not be compared"),
    (ELEMENTS, None, "carries no element list"),
])
def test_elements_that_cannot_be_compared(tmp_path, caplog, pdb_elements, qm_elements, message):
    pdb = make_pdb(tmp_path, pdb_elements)
    run("matrix", pdb, **make_input(elements=qm_elements))
    assert len(warnings_of(caplog)) == 1 and message in warnings_of(caplog)[0]
    with pytest.raises(IEDACheckError, match=message):
        run("matrix", pdb, strict=True, **make_input(elements=qm_elements))


def test_molden_atomic_number_is_used_rather_than_the_name(tmp_path):
    """Atom names like CA would otherwise read as calcium."""
    path = tmp_path / "names.molden"
    path.write_text("\n".join(["[Molden Format]", "[Atoms] AU", "CA 1 6 0.0 0.0 0.0", "CL 2 17 0.0 0.0 3.0", ""]))
    molden = Molden()
    molden.read_file(str(path))
    assert [atom.file_atomic_number for atom in molden.atoms] == [6, 17]
    ao = np.array([1, 2])
    checks.check_atoms(make_pdb(tmp_path, ("C", "Cl")), [a.file_atomic_number for a in molden.atoms], ao, strict=True)


# Occupations, shapes, S
###############################################################################
def test_no_occupied_orbital_raises(tmp_path):
    with pytest.raises(ValueError, match="No molecular orbital"):
        run("matrix", make_pdb(tmp_path), **make_input(occupations=[0.0] * 6))


def test_no_occupied_orbital_raises_on_the_fast_aux_path(tmp_path):
    """The fast AUX reader keeps only occupied MOs: without any, the sum would be a silent 0."""
    aux = SimpleNamespace(ieda_mo_coefficients=np.empty((0, 6), np.float32), ieda_mo_occupations=np.empty(0),
                          ieda_s_matrix=make_system()[1], ao_atomindex=AO_ATOMINDEX, atom_el=list(ELEMENTS))
    with pytest.raises(ValueError, match="No molecular orbital"):
        run("two_sel", make_pdb(tmp_path), aux=aux)


@pytest.mark.parametrize("method", ["matrix", "two_sel"])
def test_fractional_occupation_is_an_error_when_strict(tmp_path, method):
    data = make_input(occupations=[2.0, 2.0, 2.0, 2.0, 1.75, 0.25])
    run(method, make_pdb(tmp_path), **data)
    with pytest.raises(IEDACheckError, match="2 included MOs have an occupation other than 0 or 2"):
        run(method, make_pdb(tmp_path), strict=True, **data)


@pytest.mark.parametrize("strict", [False, True])
def test_s_without_unit_diagonal_raises(tmp_path, strict):
    s = make_system()[1]
    s[2, 2] = 1.01
    with pytest.raises(IEDACheckError, match=r"max \|diag\(S\) - 1\| = 1.000e-02"):
        run("two_sel", make_pdb(tmp_path), strict=strict, **make_input(s=s))


def test_s_of_another_size_raises(tmp_path):
    """A larger S would otherwise be indexed without complaint by the kernels."""
    with pytest.raises(IEDACheckError, match=r"6 AOs in the basis.*S matrix \(7, 7\)"):
        run("matrix", make_pdb(tmp_path), **make_input(s=np.eye(7)))


# Orbital normalisation and electron count
###############################################################################
@pytest.mark.parametrize("scaled_mo", [0, 5], ids=["first", "last-occupied"])
@pytest.mark.parametrize("method", ["matrix", "two_sel"])
def test_coefficients_that_do_not_match_s(tmp_path, caplog, method, scaled_mo):
    coefficients = make_system()[0]
    coefficients[scaled_mo] *= 1.001  # c^T S c = 1.002001
    data = make_input(coefficients=coefficients)
    run(method, make_pdb(tmp_path), **data)

    found = [m for m in warnings_of(caplog) if "[MO normalisation]" in m]
    assert len(found) == 1
    assert f"= 2.001e-03 (occupied MO {scaled_mo + 1} of 6" in found[0]
    with pytest.raises(IEDACheckError, match="MO normalisation"):
        run(method, make_pdb(tmp_path), strict=True, **data)


def test_normalisation_of_weighted_orbitals(tmp_path, caplog):
    """The check must undo the sqrt(n/2) weighting: here n = 2, 1.5, 1, 1, 0.5, 0.1."""
    with caplog.at_level(logging.INFO):
        run("matrix", make_pdb(tmp_path), **make_input(occupations=[2.0, 1.5, 1.0, 1.0, 0.5, 0.1]))
    assert "IEDA check [MO normalisation] OK" in caplog.text
    assert "IEDA check [electron count] OK" in caplog.text
    assert "sum of occupations = 6.1000000 e" in caplog.text


@pytest.mark.parametrize("gpu", GPU)
def test_wrong_electron_count(tmp_path, caplog, gpu):
    """MO 4 of 6 is not in the normalisation sample: only the electron count sees it."""
    coefficients = make_system()[0]
    coefficients[3] *= 1.01
    data = make_input(coefficients=coefficients)
    pdb = make_pdb(tmp_path)
    run("matrix", pdb, gpu=gpu, **data)

    assert len(warnings_of(caplog)) == 1
    assert "[electron count] FAILED: sum of the matrix = 12.04020" in warnings_of(caplog)[0]
    assert "sum of occupations = 12.0000000 e" in warnings_of(caplog)[0]

    out = tmp_path / "strict"
    with pytest.raises(IEDACheckError, match="electron count"):
        run("matrix", pdb, gpu=gpu, strict=True, write=True, out_format="npy", path_out=str(out), **data)
    assert not list(tmp_path.glob("strict*"))  # nothing is written after a failed check

    run("matrix", pdb, gpu=gpu, strict=True, electron_rtol=1e-2, **data)


def test_electron_count_of_a_partial_matrix_is_not_claimed(caplog):
    with caplog.at_level(logging.INFO):
        checks.check_electron_count(np.ones((2, 2)), np.array([2.0]), False, strict=True)
    assert "IEDA check [electron count] NOT CHECKED" in caplog.text
    assert "OK" not in caplog.text


def test_declared_number_of_electrons(tmp_path, caplog):
    """MOPAC writes occupations 2 and 0 for restricted open shells, so an electron disappears."""
    coefficients, s = make_system(2)
    aux = SimpleNamespace(ieda_mo_coefficients=coefficients, ieda_mo_occupations=np.array([2.0, 2.0]),
                          ieda_s_matrix=s, ao_atomindex=AO_ATOMINDEX, atom_el=list(ELEMENTS), num_electrons=5)
    run("matrix", make_pdb(tmp_path), aux=aux)
    assert warnings_of(caplog) == ["IEDA check [declared electrons] FAILED: sum of occupations = 4.0000, the QM output "
                                   "declares 5 electrons. Occupied orbitals are missing (open shell?)."]
    with pytest.raises(IEDACheckError, match="declared electrons"):
        run("two_sel", make_pdb(tmp_path), aux=aux, strict=True)


def test_2luf_electron_count(caplog):
    """851 electrons, 13 fractional occupations; the PDB has no element column."""
    with caplog.at_level(logging.INFO):
        Pipeline().matrix(pdb=str(BENCH / "2luf_ph74.pdb"), qm_sof="xTB", qm=str(BENCH / "xTB" / "molden.zip"),
                          write=False)
    assert "IEDA check [electron count] OK" in caplog.text
    assert "sum of occupations = 850.9999999 e" in caplog.text or "sum of occupations = 851.000" in caplog.text
    assert "304 of 304 atoms could not be compared" in caplog.text


# Selections
###############################################################################
def test_selection_without_atoms(tmp_path):
    with pytest.raises(ValueError, match="Selection 'chain C' matches no atom"):
        IEDA().two_sel(sel_a="chain A", sel_b="chain C", pdb=make_pdb(tmp_path), **make_input())


# Pipeline with real files: H2, one s primitive per atom
###############################################################################
ALPHA, DISTANCE = 0.5, 1.4  # bohr
H2_PDB = ("ATOM      1  H1  HYD A   1       0.000   0.000   0.000  1.00  0.00           H  \n"
          "ATOM      2  H2  HYD B   2       0.000   0.000   0.741  1.00  0.00           H  \n"
          "END\n")


def h2_molden(occupation=2.0, scale=1.0):
    overlap = np.exp(-ALPHA * DISTANCE**2 / 2)
    c = scale / np.sqrt(2 * (1 + overlap))
    lines = ["[Molden Format]", "[Title]", "[Atoms] AU", "H 1 1 0.0 0.0 0.0", f"H 2 1 0.0 0.0 {DISTANCE}", "[GTO]"]
    for atom in (1, 2):
        lines += [f"{atom} 0", "s 1 1.0", f"{ALPHA} {(2 * ALPHA / np.pi) ** 0.75:.15E}", ""]
    lines += ["[MO]", "Sym= 1", "Ene= -1.0", "Spin= Alpha", f"Occup= {occupation}", f"1 {c:.15E}", f"2 {c:.15E}"]
    return "\n".join(lines) + "\n"


def h2_files(tmp_path, **kwargs):
    (tmp_path / "h2.pdb").write_text(H2_PDB)
    (tmp_path / "h2.molden").write_text(h2_molden(**kwargs))
    return str(tmp_path / "h2.pdb"), str(tmp_path / "h2.molden")


@pytest.mark.parametrize("kwargs, check", [({"occupation": 1.5}, "occupation other than 0 or 2"),
                                          ({"scale": 1.01}, "MO normalisation")])
def test_pipeline_strict(tmp_path, kwargs, check):
    pdb, qm = h2_files(tmp_path, **kwargs)
    pipeline = Pipeline()
    for strict in (False, "False"):
        pipeline.two_sel(pdb=pdb, qm_sof="molden", qm=qm, strict=strict, **SEL)
        pipeline.matrix(pdb=pdb, qm_sof="molden", qm=qm, write=False, strict=strict)
    with pytest.raises(IEDACheckError, match=check):
        pipeline.two_sel(pdb=pdb, qm_sof="molden", qm=qm, strict=True, **SEL)
    with pytest.raises(IEDACheckError, match=check):
        pipeline.matrix(pdb=pdb, qm_sof="molden", qm=qm, write=False, strict=True)


# ZIP archives with more than one file
###############################################################################
def make_zip(tmp_path, entries, name="two.zip"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for entry, text in entries.items():
            archive.writestr(entry, text)
    return str(path)


def test_zip_with_two_files_needs_the_entry(tmp_path):
    path = make_zip(tmp_path, {"old.txt": "old", "new.txt": "new"})
    message = "has 2 entries: old.txt, new.txt"
    with pytest.raises(ValueError, match=message):
        core.read_file(path)
    with pytest.raises(ValueError, match=message):
        list(core.iter_text_file(path))
    assert core.read_file(path, "new.txt") == "new"
    assert list(core.iter_text_file(path, "new.txt")) == ["new"]
    with pytest.raises(ValueError, match="no entry 'other.txt'"):
        core.read_file(path, "other.txt")


def test_zip_directories_are_not_entries(tmp_path):
    assert core.read_file(make_zip(tmp_path, {"d/": "", "d/a.txt": "a"})) == "a"


def test_entry_for_a_file_that_is_not_a_zip(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    with pytest.raises(ValueError, match="not a .zip"):
        core.read_file(str(tmp_path / "a.txt"), "a.txt")


@pytest.mark.parametrize("reader", [
    lambda path, **kw: Molden().read_file(path, **kw),
    lambda path, **kw: OrcaOut().read_file(path, **kw),
    lambda path, **kw: AUX().read_ieda_data(path, **kw),
    lambda path, **kw: AUX().read_file(path, **kw),
    lambda path, **kw: OverlapMatrix().read_from_multiwfn(path, **kw),
    lambda path, **kw: overlap_from_molden(path, **kw),
], ids=["molden", "orca", "aux-ieda", "aux", "multiwfn", "overlap-from-molden"])
def test_every_reader_refuses_to_choose_an_entry(tmp_path, reader):
    path = make_zip(tmp_path, {"a.molden": h2_molden(), "b.molden": h2_molden()})
    with pytest.raises(ValueError, match="has 2 entries"):
        reader(path)


def test_pipeline_reads_the_indicated_entry(tmp_path):
    """The entry is used for the MOs and again to compute S."""
    pdb, qm = h2_files(tmp_path)
    archive = make_zip(tmp_path, {"good.molden": h2_molden(), "bad.molden": h2_molden(scale=1.3)})
    pipeline = Pipeline()
    expected = pipeline.two_sel(pdb=pdb, qm_sof="molden", qm=qm, **SEL)
    with pytest.raises(ValueError, match="has 2 entries"):
        pipeline.two_sel(pdb=pdb, qm_sof="molden", qm=archive, **SEL)
    result = pipeline.two_sel(pdb=pdb, qm_sof="molden", qm=archive, qm_member="good.molden", strict=True, **SEL)
    assert result == pytest.approx(expected, rel=1e-7)
    matrix = pipeline.matrix(pdb=pdb, qm_sof="molden", qm=archive, qm_member="good.molden", write=False, strict=True)
    assert matrix.sum(dtype=np.float64) == pytest.approx(2.0, rel=1e-6)


# Open shell in the AUX and ORCA readers
###############################################################################
def aux_text(extra=(), keywords=" PM7 1SCF AUX", title=" closed shell with beta sheet"):
    return "\n".join([
        " START OF MOPAC FILE", f' KEYWORDS="{keywords}"', f" TITLE={title}",
        " ATOM_EL[0002]=", "  H  H", " ATOM_SYMTYPE[0002]=", " S S", " AO_ATOMINDEX[0002]=", " 1 2",
        " NUM_ELECTRONS=2", *extra,
        " OVERLAP_MATRIX[000003]=", " #  Lower half triangle only", " 1.0000 0.5000 1.0000",
        " LMO_VECTORS[0004]=", " 0.5774 0.5774 0.7 -0.7",
        " MOLECULAR_ORBITAL_OCCUPANCIES[0002]=", " 2.0000 0.0000", " END OF MOPAC FILE", ""])


def test_closed_shell_aux_is_read(tmp_path):
    (tmp_path / "rhf.aux").write_text(aux_text())
    aux = AUX()
    aux.read_ieda_data(str(tmp_path / "rhf.aux"))
    assert aux.atom_el == ["H", "H"] and aux.num_electrons == 2
    AUX().read_file(str(tmp_path / "rhf.aux"))


@pytest.mark.parametrize("kwargs", [
    {"keywords": " PM7 UHF 1SCF AUX"},
    {"extra": (" ALPHA_EIGENVECTORS[0004]=", " 1 0 0 1")},
    {"extra": (" BETA_EIGENVECTORS[0004]=", " 1 0 0 1")},
    {"extra": (" ALPHA_MOLECULAR_ORBITAL_OCCUPANCIES[0002]=", " 1 0")},
    {"extra": (" NUM_ALPHA_ELECTRONS=2",)},
], ids=["keyword", "alpha-vectors", "beta-vectors", "alpha-occupancies", "num-alpha"])
@pytest.mark.parametrize("method", ["read_ieda_data", "read_file"])
def test_unrestricted_aux_raises(tmp_path, kwargs, method):
    (tmp_path / "uhf.aux").write_text(aux_text(**kwargs))
    with pytest.raises(NotImplementedError, match="unrestricted"):
        getattr(AUX(), method)(str(tmp_path / "uhf.aux"))


@pytest.mark.parametrize("line", [
    " Hartree-Fock type      HFTyp           .... UHF",
    "                 SPIN UP ORBITALS",
    "                 SPIN DOWN ORBITALS",
])
def test_unrestricted_orca_raises(tmp_path, line):
    (tmp_path / "uhf.out").write_text(f"header\n{line}\n")
    with pytest.raises(NotImplementedError, match="unrestricted"):
        OrcaOut().read_file(str(tmp_path / "uhf.out"))


def test_restricted_orca_keeps_the_atoms_of_the_last_geometry(tmp_path):
    """An optimisation prints the coordinates once per step; they must not pile up."""
    block = ["CARTESIAN COORDINATES (ANGSTROEM)", "---------------------------------",
             "  C      0.000000    0.000000    0.000000", "  O      0.000000    0.000000    1.130000", ""]
    text = [" Hartree-Fock type      HFTyp           .... RHF", *block, *block, ""]
    (tmp_path / "opt.out").write_text("\n".join(text))
    orca = OrcaOut()
    orca.read_file(str(tmp_path / "opt.out"))
    assert list(orca.atom_el) == ["C", "O"]
    assert orca.cartesian_coordinates_angstrom.shape == (2, 3)


# Radial distribution
###############################################################################
PAIR_VALUES = {(0, 1): 9.7e-3, (0, 2): -2.9e-3, (0, 3): 5e-5, (0, 4): -5e-6, (0, 5): 2e-5}


def radial_inputs(tmp_path):
    lines = [f"ATOM  {i + 1:5d}  O{i:<2d} HOH {'A' if i == 0 else 'B'}{i + 1:4d}    {1.5 * i:8.3f}{0.0:8.3f}{0.0:8.3f}"
             "  1.00  0.00           O\n" for i in range(6)]
    (tmp_path / "six.pdb").write_text("".join(lines) + "END\n")
    matrix = np.zeros((6, 6))
    for (i, j), value in PAIR_VALUES.items():
        matrix[i, j] = matrix[j, i] = value
    np.save(tmp_path / "ied.npy", matrix)
    return PDB(str(tmp_path / "six.pdb")), pd.DataFrame(matrix)


def read_ieds(path):
    with open(path) as handle:
        return [row["ied"] for row in json.load(handle)]


@pytest.mark.parametrize("line", [True, False])
def test_radial_distribution_filters_by_absolute_value(tmp_path, line):
    pdb, df = radial_inputs(tmp_path)
    out = str(tmp_path / "rd.json")
    IEDA().radial_distribution(sel="chain A", pdb=pdb, df=df, path_out=out, line=line)
    assert read_ieds(out) == [9.7e-3, -2.9e-3, 5e-5, 2e-5]  # sorted by distance, |v| > 1e-5
    assert (tmp_path / "rd.png").exists()


def test_radial_distribution_threshold_is_a_parameter(tmp_path):
    radial_inputs(tmp_path)
    out = str(tmp_path / "rd.json")
    Pipeline().radial_distribution(sel="chain A", pdb=str(tmp_path / "six.pdb"), ied=str(tmp_path / "ied.npy"),
                                   out=out, min_abs_ied=1e-3, intramol=False, pep_bond="True")
    assert read_ieds(out) == [9.7e-3, -2.9e-3]


def test_radial_distribution_without_negative_values(tmp_path):
    pdb, df = radial_inputs(tmp_path)
    out = str(tmp_path / "rd.json")
    IEDA().radial_distribution(sel="chain A", pdb=pdb, df=df.abs(), path_out=out)
    assert len(read_ieds(out)) == 4


# Normalisation of the plots
###############################################################################
def test_log_normalisation_refuses_negative_values():
    with pytest.raises(ValueError, match=r"1 values are negative \(minimum -3.000e-01\).*'MinMax'.*'No'"):
        IEDA().normalize_dataframe(pd.DataFrame([[1.0, -0.3], [0.5, 2.0]]), type_norm="MinMaxLog")


def test_log_normalisation_of_non_negative_values_is_unchanged():
    df = pd.DataFrame([[0.0, 1.0], [10.0, 100.0]])
    x = np.log(df.values + 1e-10)
    np.testing.assert_array_equal(IEDA().normalize_dataframe(df).values, (x - x.min()) / (x.max() - x.min()))


@pytest.mark.parametrize("values", [[[1.0, -0.3], [-0.3, 2.0]], [[1.0, 0.3], [0.3, 2.0]]], ids=["signed", "positive"])
@pytest.mark.parametrize("norm", ["MinMax", "No"])
def test_the_named_alternatives_can_be_plotted(tmp_path, values, norm):
    """MinMax and all-positive data used to fail in TwoSlopeNorm."""
    out = tmp_path / "map.png"
    IEDA().plot_heatmap(pd.DataFrame(values), norm=norm, figsize=(4, 3), figname=str(out))
    assert out.exists()


# make_density
###############################################################################
@pytest.mark.parametrize("occupations", [[2.0, 2.0, 2.0, 0.0], [2.0, 0.0, 1.0, 0.25]], ids=["closed", "open"])
def test_make_density_against_numpy(occupations):
    coefficients, s = make_system(4)
    mos = make_molden(coefficients, occupations).MOs
    expected = np.einsum("i,ia,ib->ab", np.array(occupations), coefficients, coefficients)

    density = DensityMatrix().make_density(mos, nelec=sum(occupations))

    assert density.dtype == np.float64
    # float64 sums of 4 terms per element.
    np.testing.assert_allclose(density, expected, rtol=0, atol=16 * np.finfo(float).eps * np.abs(expected).max())
    np.testing.assert_array_equal(DensityMatrix().make_density(mos), density)
    assert np.sum(density * s) == pytest.approx(sum(occupations), rel=1e-12)  # tr(PS) = number of electrons


def test_make_density_refuses_a_wrong_number_of_electrons():
    mos = make_molden(make_system(4)[0], [2.0, 2.0, 1.0, 0.0]).MOs
    with pytest.raises(ValueError, match="nelec = 6"):
        DensityMatrix().make_density(mos, nelec=6)
