"""
Consistency checks of the inputs and of the result of an IED calculation.

The danger in production is a wrong number, not a crash. Every check logs what it
compared and the value it found, as "IEDA check [name] OK: ..." or
"... FAILED: ...", so a job log shows what was verified.

What is certainly wrong raises IEDACheckError. What is suspicious but may be
legitimate logs a warning, and raises IEDACheckError when strict=True.
"""
# Imports
###############################################################################
import logging
import numpy as np
###############################################################################

# Constants
###############################################################################
UNIT_DIAGONAL_TOLERANCE = 1e-3  # |S[i,i] - 1|
ORBITAL_NORM_TOLERANCE = 1e-5  # |c_i^T S c_i - 1|
ORBITAL_NORM_SAMPLES = 5
ELECTRON_RTOL = 1e-6  # |sum(IED matrix) - sum(n_i)| / sum(n_i)
_ROWS_PER_BLOCK = 1024  # rows of S converted to float64 at once

_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At "
    "Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn "
    "Nh Fl Mc Lv Ts Og"
).split()


# Classes
###############################################################################
class IEDACheckError(ValueError):
    """A consistency check of an IED calculation failed."""


# Functions
###############################################################################
def passed(name: str, message: str) -> None:
    logging.info(f"IEDA check [{name}] OK: {message}")


def not_checked(name: str, message: str) -> None:
    """The check does not apply to this calculation. Say so instead of staying silent."""
    logging.info(f"IEDA check [{name}] NOT CHECKED: {message}")


def suspect(name: str, message: str, strict: bool) -> None:
    """Suspicious but possibly legitimate: warn, or raise if strict."""
    message = f"IEDA check [{name}] FAILED: {message}"
    if strict:
        raise IEDACheckError(message)
    logging.warning(message)


def fail(name: str, message: str) -> None:
    """Certainly wrong: always raise."""
    raise IEDACheckError(f"IEDA check [{name}] FAILED: {message}")


def element_symbol(value) -> str:
    """
    Element symbol from a symbol or name ('CL' -> 'Cl', 'C12' -> 'C') or from an
    atomic number (6 -> 'C'). Deuterium and tritium are 'H'. '' if it is not an element.
    """
    if isinstance(value, (int, np.integer)):
        return _SYMBOLS[value - 1] if 0 < value <= len(_SYMBOLS) else ""
    text = str(value).strip().rstrip("0123456789+-").capitalize()
    if text in ("D", "T"):
        return "H"
    return text if text in _SYMBOLS else ""


def check_atoms(pdb, qm_elements, ao_atomindex, strict: bool = False) -> None:
    """
    The PDB and the QM output must describe the same atoms in the same order,
    because AOs are assigned to PDB atoms by number only: atom k of the QM output
    (1-based) is the PDB atom with pdb.data.inid == k - 1.

    Parameters
    ----------
    pdb : PDB
    qm_elements : sequence of symbols or atomic numbers, one per atom of the QM
        output in its order, or None/empty if the output has no element list.
    ao_atomindex : array (n_ao,), 1-based atom number of each AO.

    Raises IEDACheckError if the number of atoms or any element differs. Elements
    that cannot be compared (e.g. blank element column of the PDB) are suspect.
    """
    if len(ao_atomindex) == 0:
        fail("atoms", "the QM output has no atomic orbitals.")
    lowest, highest = int(np.min(ao_atomindex)), int(np.max(ao_atomindex))
    n_pdb = int(pdb.data.size)
    has_elements = qm_elements is not None and len(qm_elements) > 0
    n_qm = len(qm_elements) if has_elements else highest

    inid = np.asarray(pdb.data.inid)
    if not np.array_equal(np.sort(inid), np.arange(n_pdb)):
        fail("atoms", f"the PDB atom numbers (data.inid) must be 0 to {n_pdb - 1}, each once; "
                      f"they go from {inid.min()} to {inid.max()}. AOs would be given to the wrong atoms.")

    mismatch, unknown = None, []
    if has_elements:
        for i, (in_pdb, number) in enumerate(zip(pdb.data.elements, inid)):
            if number >= len(qm_elements):
                continue  # the number of atoms differs, reported below
            in_qm = qm_elements[number]
            a, b = element_symbol(in_pdb), element_symbol(in_qm)
            if not a or not b:
                unknown.append((i + 1, str(in_pdb), b or str(in_qm)))
            elif a != b:
                mismatch = (f"first different element at atom {i + 1}: {a} in the PDB "
                            f"({pdb.data.names[i]} {pdb.data.resnames[i]} {pdb.data.resseq[i]}), {b} in the QM output.")
                break

    if n_qm != n_pdb or lowest < 1 or highest > n_pdb:
        fail("atoms", f"the PDB has {n_pdb} atoms and the QM output has {n_qm} "
                      f"(AOs on atoms {lowest} to {highest}). {mismatch or ''}".strip())
    if mismatch:
        fail("atoms", f"{mismatch} The PDB must list the atoms in the order of the QM calculation.")

    passed("atoms", f"{n_pdb} atoms in the PDB and in the QM output.")
    if not has_elements:
        suspect("elements", "the QM data carries no element list, so the atom order could not be verified.", strict)
    elif unknown:
        position, in_pdb, in_qm = unknown[0]
        suspect("elements", f"{len(unknown)} of {n_pdb} atoms could not be compared, so their order is not verified. "
                            f"First: atom {position}, PDB element '{in_pdb}', QM element '{in_qm}'.", strict)
    else:
        passed("elements", f"same element at all {n_pdb} positions.")


def check_shapes(mo_coefficients, s_matrix, ao_atomindex) -> None:
    """C (n_mos, n_ao), S (n_ao, n_ao) and the AO list must have the same n_ao."""
    n_ao = len(ao_atomindex)
    c_shape, s_shape = np.shape(mo_coefficients), np.shape(s_matrix)
    if len(c_shape) != 2 or c_shape[1] != n_ao or s_shape != (n_ao, n_ao):
        fail("shapes", f"{n_ao} AOs in the basis, MO coefficients {c_shape}, S matrix {s_shape}.")
    passed("shapes", f"{c_shape[0]} MOs, {n_ao} AOs, S {s_shape}.")


def check_unit_diagonal(s_matrix: np.ndarray, tolerance: float = UNIT_DIAGONAL_TOLERANCE) -> None:
    """Atomic orbitals are normalised, so diag(S) = 1."""
    deviation = float(np.max(np.abs(np.diagonal(s_matrix) - 1.0)))
    if not deviation <= tolerance:  # also catches NaN
        fail("S diagonal", f"max |diag(S) - 1| = {deviation:.3e}, tolerance {tolerance:.0e}. "
                           "The S matrix does not belong to normalised AOs.")
    passed("S diagonal", f"max |diag(S) - 1| = {deviation:.3e}, tolerance {tolerance:.0e}.")


def check_orbital_norms(mo_coefficients: np.ndarray, occupations: np.ndarray, s_matrix: np.ndarray,
                        strict: bool = False, tolerance: float = ORBITAL_NORM_TOLERANCE,
                        n_samples: int = ORBITAL_NORM_SAMPLES) -> None:
    """
    c_i^T S c_i = 1 for a sample of the occupied MOs: detects C and S that do not match.

    mo_coefficients (n_mos, n_ao) are the weighted ones, c_i sqrt(n_i/2), and
    occupations (n_mos,) the n_i in electrons. The sample is evenly spaced in the
    file order and includes the first and the last occupied MO (the HOMO when the
    file is sorted by energy). Cost O(n_samples n_ao^2), in float64.
    """
    n_mos = occupations.size
    rows = np.unique(np.linspace(0, n_mos - 1, min(n_samples, n_mos)).round().astype(int))
    c = np.asarray(mo_coefficients[rows], dtype=np.float64) * np.sqrt(2.0 / occupations[rows])[:, np.newaxis]
    s_c = np.empty((s_matrix.shape[0], rows.size))
    for start in range(0, s_matrix.shape[0], _ROWS_PER_BLOCK):
        block = slice(start, start + _ROWS_PER_BLOCK)
        s_c[block] = s_matrix[block].astype(np.float64) @ c.T
    norms = np.einsum("ki,ik->k", c, s_c)

    deviations = np.abs(norms - 1.0)
    worst = int(np.argmax(deviations))  # NaN counts as the largest
    message = (f"max |c^T S c - 1| = {deviations[worst]:.3e} (occupied MO {rows[worst] + 1} of {n_mos}, "
               f"c^T S c = {norms[worst]:.8f}), tolerance {tolerance:.0e}, {rows.size} MOs sampled.")
    if not deviations[worst] <= tolerance:
        suspect("MO normalisation", f"{message} The MO coefficients and S do not match.", strict)
    else:
        passed("MO normalisation", message)


def check_declared_electrons(sum_occupations: float, declared, strict: bool = False) -> None:
    """
    Compare sum(n_i) with the number of electrons written by the QM program, if any.

    A difference means electrons without an occupied MO, as in an open-shell
    calculation written with occupations 2 and 0 only.
    """
    try:
        declared = float(declared)
    except (TypeError, ValueError):
        declared = 0.0
    if declared <= 0:
        not_checked("declared electrons", "the QM data does not give the number of electrons.")
        return
    message = f"sum of occupations = {sum_occupations:.4f}, the QM output declares {declared:.0f} electrons."
    if not abs(sum_occupations - declared) < 0.5:
        suspect("declared electrons", f"{message} Occupied orbitals are missing (open shell?).", strict)
    else:
        passed("declared electrons", message)


def check_electron_count(ied_matrix: np.ndarray, occupations: np.ndarray, covers_all_atoms: bool,
                         strict: bool = False, rtol: float = ELECTRON_RTOL) -> None:
    """The sum of the IED matrix over all atom pairs equals sum(n_i), in electrons."""
    if not covers_all_atoms:
        not_checked("electron count", "the matrix does not cover all atoms with AOs.")
        return
    total = float(np.sum(ied_matrix, dtype=np.float64))
    expected = float(np.sum(occupations))
    relative = abs(total - expected) / expected
    message = (f"sum of the matrix = {total:.7f} e, sum of occupations = {expected:.7f} e, "
               f"relative difference {relative:.2e}, tolerance {rtol:.0e}.")
    if not relative <= rtol:
        suspect("electron count", message, strict)
    else:
        passed("electron count", message)
