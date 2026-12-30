# Imports
###############################################################################
import os
from dataclasses import dataclass

import numpy as np

from ieda.core import open_text_file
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

# Constants
###############################################################################
_BOHR_IN_ANGSTROM = 0.529177210903  # CODATA 2018
_L_OF_SHELL = {"s": 0, "p": 1, "d": 2}
# Cartesian exponents (x, y, z) in Molden order: x y z and xx yy zz xy xz yz.
_CARTESIAN = {
    0: ((0, 0, 0),),
    1: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    2: ((2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)),
}
# A shell coefficient refers to the xx norm; xy, xz and yz need sqrt(3) more.
_COMPONENT_FACTOR = {
    0: (1.0,),
    1: (1.0, 1.0, 1.0),
    2: (1.0, 1.0, 1.0, np.sqrt(3.0), np.sqrt(3.0), np.sqrt(3.0)),
}
_DOUBLE_FACTORIAL = {0: 1.0, 1: 1.0, 2: 3.0}  # (2l - 1)!!
_SPHERICAL_D_TAGS = ("[5d]", "[5d10f]", "[5d7f]")
# Primitive pairs evaluated at once; bounds the temporary memory (~ 0.1-0.2 GB).
_CHUNK_PRIMITIVE_PAIRS = 1 << 19


# Parsing
###############################################################################
@dataclass(frozen=True)
class _Shell:
    center: tuple  # (x, y, z), bohr
    l: int
    exponents: tuple  # bohr^-2
    coefficients: tuple
    first_ao: int  # 0-based row/column of S


def _number(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def _parse_molden(path: str, member: str = None) -> tuple:
    """Return (shells, n_ao) from the [Atoms] and [GTO] blocks, streaming the file."""
    atoms, shells = {}, []
    block, unit_to_bohr, center = None, None, None
    n_ao = 0
    spherical_d = False
    first_mo_indices, first_mo_done = [], False

    with open_text_file(path, member) as handle:
        lines = iter(handle)
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("["):
                tag = stripped[: stripped.find("]") + 1].lower()
                if tag in _SPHERICAL_D_TAGS:
                    spherical_d = True
                if tag == "[sto]":
                    raise ValueError("Slater orbitals ([STO]) are not supported.")
                block = tag
                if tag == "[atoms]":
                    unit = stripped[len(tag):].strip().strip("()").lower()
                    if unit == "au":
                        unit_to_bohr = 1.0
                    elif unit in ("angs", "angstrom"):
                        unit_to_bohr = 1.0 / _BOHR_IN_ANGSTROM
                    else:
                        raise ValueError(f"[Atoms] unit must be AU or Angs, got '{unit}'.")
                continue
            tokens = stripped.split()
            if not tokens:
                continue

            if block == "[atoms]":
                atoms[int(tokens[1])] = tuple(_number(t) * unit_to_bohr for t in tokens[3:6])
            elif block == "[gto]":
                label = tokens[0].lower()
                if label[0].isalpha():
                    if label not in _L_OF_SHELL:
                        raise ValueError(
                            f"Shell '{label}' is not supported: only s, p and cartesian d."
                        )
                    if center is None:
                        raise ValueError("Shell found before an atom line in [GTO].")
                    if len(tokens) > 2 and _number(tokens[2]) not in (0.0, 1.0):
                        raise ValueError(f"Shell scale factor {tokens[2]} is not supported.")
                    n_primitives = int(tokens[1])
                    exponents, coefficients = [], []
                    for _ in range(n_primitives):
                        primitive = next(lines, "").split()
                        if len(primitive) != 2:
                            raise ValueError(f"Bad primitive line in [GTO]: {primitive}")
                        exponents.append(_number(primitive[0]))
                        coefficients.append(_number(primitive[1]))
                    l = _L_OF_SHELL[label]
                    shells.append(_Shell(center, l, tuple(exponents), tuple(coefficients), n_ao))
                    n_ao += len(_CARTESIAN[l])
                else:
                    atom_number = int(tokens[0])
                    if atom_number not in atoms:
                        raise ValueError(f"[GTO] refers to unknown atom {atom_number}.")
                    center = atoms[atom_number]
            elif block == "[mo]" and not first_mo_done:
                # Only the first MO is read, to check the number of AOs.
                if "=" in stripped:
                    first_mo_done = bool(first_mo_indices)
                else:
                    first_mo_indices.append(int(tokens[0]))
                # The rest of [MO] grows as n_ao**2 and is not needed.
                if first_mo_done and shells:
                    break

    if not shells:
        raise ValueError(f"No [GTO] basis found in '{path}'.")
    if spherical_d and any(shell.l == 2 for shell in shells):
        raise ValueError("Spherical d functions ([5D]) are not supported, only cartesian d.")
    if first_mo_indices and first_mo_indices != list(range(1, n_ao + 1)):
        raise ValueError(
            f"The first MO lists {len(first_mo_indices)} coefficients, but [GTO] defines "
            f"{n_ao} cartesian AOs."
        )
    return shells, n_ao


# Integrals
###############################################################################
def _overlap_1d(l_a: int, l_b: int, pa: np.ndarray, pb: np.ndarray, inv_2p: np.ndarray) -> list:
    """Obara-Saika table t[i][j] of 1D overlaps divided by the s-s overlap."""
    table = [[None] * (l_b + 1) for _ in range(l_a + 1)]
    table[0][0] = np.ones_like(inv_2p)
    for i in range(l_a + 1):
        for j in range(l_b + 1):
            if i == 0 and j == 0:
                continue
            if i > 0:
                value = pa * table[i - 1][j]
                if i > 1:
                    value += (i - 1) * inv_2p * table[i - 2][j]
                if j > 0:
                    value += j * inv_2p * table[i - 1][j - 1]
            else:
                value = pb * table[i][j - 1]
                if j > 1:
                    value += (j - 1) * inv_2p * table[i][j - 2]
            table[i][j] = value
    return table


def _group_shells(shells: list, coefficients_include_normalization: bool) -> list:
    """Stack shells with equal (l, number of primitives) into arrays."""
    groups = {}
    for shell in shells:
        groups.setdefault((shell.l, len(shell.exponents)), []).append(shell)

    stacked = []
    for (l, _), members in groups.items():
        centers = np.array([s.center for s in members], dtype=np.float64)
        exponents = np.array([s.exponents for s in members], dtype=np.float64)
        coefficients = np.array([s.coefficients for s in members], dtype=np.float64)
        first_ao = np.array([s.first_ao for s in members], dtype=np.intp)
        if not coefficients_include_normalization:
            coefficients = coefficients * (
                (2.0 * exponents / np.pi) ** 0.75
                * (4.0 * exponents) ** (l / 2)
                / np.sqrt(_DOUBLE_FACTORIAL[l])
            )
        stacked.append((l, centers, exponents, coefficients, first_ao))
    return stacked


def _fill_block(s_matrix, l_a, centers_a, exps_a, coefs_a, first_a,
                l_b, centers_b, exps_b, coefs_b, first_b) -> None:
    """Write the AO block of every (shell in a, shell in b) pair and its transpose."""
    # Axes: (shell a, shell b, primitive a, primitive b).
    alpha = exps_a[:, None, :, None]
    beta = exps_b[None, :, None, :]
    p = alpha + beta
    ab = centers_a[:, None, :] - centers_b[None, :, :]
    r2 = np.einsum("abx,abx->ab", ab, ab)
    weight = (np.pi / p) ** 1.5 * np.exp(-alpha * beta / p * r2[:, :, None, None])
    weight *= coefs_a[:, None, :, None] * coefs_b[None, :, None, :]
    inv_2p = 0.5 / p

    tables = []
    for axis in range(3):
        separation = ab[:, :, axis, None, None]
        tables.append(_overlap_1d(l_a, l_b, -beta / p * separation, alpha / p * separation, inv_2p))

    for i, (ax, ay, az) in enumerate(_CARTESIAN[l_a]):
        for j, (bx, by, bz) in enumerate(_CARTESIAN[l_b]):
            values = np.einsum(
                "abkl,abkl,abkl,abkl->ab",
                weight, tables[0][ax][bx], tables[1][ay][by], tables[2][az][bz],
            )
            values *= _COMPONENT_FACTOR[l_a][i] * _COMPONENT_FACTOR[l_b][j]
            rows = (first_a + i)[:, None]
            cols = (first_b + j)[None, :]
            s_matrix[rows, cols] = values
            s_matrix[cols.T, rows.T] = values.T


def _mirror_upper(s_matrix: np.ndarray, block: int = 512) -> None:
    """Make S exactly symmetric in place by copying the upper triangle down."""
    n = s_matrix.shape[0]
    for start in range(0, n, block):
        stop = min(start + block, n)
        s_matrix[stop:, start:stop] = s_matrix[start:stop, stop:].T
        diagonal = s_matrix[start:stop, start:stop]
        lower = np.tril_indices(stop - start, -1)
        diagonal[lower] = diagonal.T[lower]


# Public function
###############################################################################
def overlap_from_molden(
    path: str | os.PathLike,
    coefficients_include_normalization: bool = True,
    member: str = None,
) -> np.ndarray:
    """AO overlap matrix S computed analytically from a Molden file.

    Parameters
    ----------
    path : str or path-like
        Molden file, or a .zip with a Molden file. s, p and cartesian d shells
        only; [Atoms] in AU or Angs.
    coefficients_include_normalization : bool, default True
        True: the [GTO] contraction coefficients already contain the primitive
        normalisation constant and are used as printed. This is what xtb writes.
        False: the coefficients refer to normalised primitives (the Molden
        convention) and are multiplied by
        (2a/pi)^(3/4) (4a)^(l/2) / sqrt((2l-1)!!).
        The file does not say which case applies, so it is not guessed. In both
        cases contracted functions are not rescaled: check diag(S) == 1.
    member : str, optional
        Entry of the .zip to read, needed when it holds more than one file.

    Returns
    -------
    np.ndarray
        float64, shape (n_ao, n_ao), dimensionless, full and exactly symmetric.
        Rows and columns follow the file: [GTO] atom blocks, shells as listed,
        p as x y z and d as xx yy zz xy xz yz (the order of the [MO]
        coefficients and of Molden.get_ao_atomindex()).
        To use it in IEDA: OverlapMatrix(matrix=S).

    Raises
    ------
    ValueError
        For f, g or sp shells, spherical d, Slater orbitals, unknown units, or
        a first MO whose length differs from the number of AOs.
    """
    shells, n_ao = _parse_molden(os.fspath(path), member)
    groups = _group_shells(shells, coefficients_include_normalization)
    s_matrix = np.zeros((n_ao, n_ao), dtype=np.float64)

    for index_a, (l_a, centers_a, exps_a, coefs_a, first_a) in enumerate(groups):
        for index_b in range(index_a, len(groups)):
            l_b, centers_b, exps_b, coefs_b, first_b = groups[index_b]
            pairs_per_row = len(first_b) * exps_a.shape[1] * exps_b.shape[1]
            chunk = max(1, _CHUNK_PRIMITIVE_PAIRS // pairs_per_row)
            for start in range(0, len(first_a), chunk):
                rows = slice(start, start + chunk)
                # Within one group, earlier shells were already paired with these.
                cols = slice(start if index_a == index_b else 0, None)
                _fill_block(
                    s_matrix,
                    l_a, centers_a[rows], exps_a[rows], coefs_a[rows], first_a[rows],
                    l_b, centers_b[cols], exps_b[cols], coefs_b[cols], first_b[cols],
                )

    _mirror_upper(s_matrix)
    return s_matrix
