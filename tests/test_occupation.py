"""IED_AB = sum_i n_i sum_{a in A} sum_{b in B} c[i,a] c[i,b] S[a,b], over every MO with n_i > 1e-8."""
import logging
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from numba import cuda

import ieda.core as core
from ieda.ieda import IEDA
from ieda.MOL.PDB import PDB
from ieda.QM.aux import AUX
from ieda.QM.MO import MO
from ieda.QM.orca_out import OrcaOut

GPU = [False, pytest.param(True, marks=pytest.mark.skipif(not cuda.is_available(), reason="no CUDA device available"))]
SOURCES = ["molden", "orca", "aux", "aux_fast"]
EPS32 = float(np.finfo(np.float32).eps)

# Three atoms with 2, 1 and 3 AOs. Chain A is atom 1, chain B is atoms 2 and 3.
AO_ATOMINDEX = np.array([1, 1, 2, 3, 3, 3], dtype=np.int32)
ATOM_AOS = [np.flatnonzero(AO_ATOMINDEX == at) for at in (1, 2, 3)]
IDS_A, IDS_B = ATOM_AOS[0], np.concatenate(ATOM_AOS[1:])
SEL = {"sel_a": "chain A", "sel_b": "chain B"}


def make_data(n_mos, seed=1):
    """MO coefficients (n_mos, n_ao) and a symmetric S (n_ao, n_ao) with unit diagonal, float64."""
    rng = np.random.default_rng(seed)
    coefficients = 0.4 * rng.standard_normal((n_mos, AO_ATOMINDEX.size))
    noise = rng.uniform(-0.3, 0.3, (AO_ATOMINDEX.size, AO_ATOMINDEX.size))
    s = (noise + noise.T) / 2
    np.fill_diagonal(s, 1.0)
    return coefficients, s


def make_pdb(tmp_path):
    lines = [f"ATOM  {i:5d}  C   ALA {chain}   1    {1.5 * i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
             for i, chain in ((1, "A"), (2, "B"), (3, "B"))]
    path = tmp_path / "three.pdb"
    path.write_text("".join(lines) + "END\n")
    return PDB(str(path))


def write_aux(path, coefficients, s, occupations):
    n_ao = AO_ATOMINDEX.size
    lower = [s[i, j] for i in range(n_ao) for j in range(i + 1)]
    path.write_text("\n".join([
        "ATOM_EL[003]=", " C C C",
        f"ATOM_SYMTYPE[{n_ao:03d}]=", " " + " S" * n_ao,
        f"AO_ATOMINDEX[{n_ao:03d}]=", " " + " ".join(map(str, AO_ATOMINDEX)),
        f"OVERLAP_MATRIX[{len(lower):05d}]=", " " + " ".join(f"{v:.17e}" for v in lower),
        f"LMO_VECTORS[{coefficients.size:05d}]=", " " + " ".join(f"{v:.17e}" for v in coefficients.ravel()),
        f"LMO_ENERGY_LEVELS[{len(occupations):03d}]=", " " + " ".join("0.0" for _ in occupations),
        f"MOLECULAR_ORBITAL_OCCUPANCIES[{len(occupations):05d}]=", " " + " ".join(map(str, occupations)),
        "END OF MOPAC FILE", ""]))


def make_source(kind, tmp_path, coefficients, s, occupations, spins=None):
    """Keyword arguments of IEDA.matrix and IEDA.two_sel for each way of giving the MOs."""
    spins = spins or ["Alpha"] * len(occupations)
    mos = []
    for i, (row, n, spin) in enumerate(zip(coefficients, occupations, spins)):
        mo = MO(id=i + 1, occupation=n, spin=spin)
        mo.coefficients = row.tolist()
        mos.append(mo)
    if kind == "molden":
        molden = SimpleNamespace(MOs=mos, get_ao_atomindex=lambda: AO_ATOMINDEX.tolist(),
                                 atoms=[SimpleNamespace(element="C")] * 3)
        return {"molden": molden, "Smatrix": SimpleNamespace(matrix=s)}
    if kind == "orca":
        return {"orca_out": SimpleNamespace(MOs=mos, ao_atomindex=AO_ATOMINDEX - 1, overlap_matrix=s,
                                            atom_el=["C"] * 3)}
    if kind == "aux":
        return {"aux": SimpleNamespace(ieda_mo_coefficients=None, get_MOs_objs=lambda: mos,
                                       ao_atomindex=AO_ATOMINDEX, atom_el=["C"] * 3,
                                       get_S_objs=lambda dtype: SimpleNamespace(matrix=s.astype(dtype)))}
    write_aux(tmp_path / "case.aux", coefficients, s, occupations)
    aux = AUX()
    aux.read_ieda_data(str(tmp_path / "case.aux"))
    return {"aux": aux}


def make_normalised_data(n_mos):
    """make_data with c^T S c = 1 for every MO, as in a real calculation."""
    coefficients, s = make_data(n_mos)
    norms = np.einsum("ia,ab,ib->i", coefficients, s, coefficients)
    return coefficients / np.sqrt(norms)[:, None], s


def reference(coefficients, s, occupations, ids_a, ids_b):
    """The formula in float64 NumPy, and the same sum of absolute values (scale of the rounding error)."""
    n = np.asarray(occupations, np.float64)
    value = np.einsum("i,ia,ib,ab->", n, coefficients[:, ids_a], coefficients[:, ids_b], s[np.ix_(ids_a, ids_b)])
    scale = np.einsum("i,ia,ib,ab->", n, np.abs(coefficients[:, ids_a]), np.abs(coefficients[:, ids_b]),
                      np.abs(s[np.ix_(ids_a, ids_b)]))
    return value, scale


def assert_matches_formula(tmp_path, kind, gpu, coefficients, s, occupations, spins=None):
    pdb = make_pdb(tmp_path)
    source = make_source(kind, tmp_path, coefficients, s, occupations, spins)
    matrix = IEDA().matrix(pdb=pdb, gpu=gpu, **source)
    two = IEDA().two_sel(pdb=pdb, gpu=gpu, **SEL, **source)

    pairs = [[reference(coefficients, s, occupations, a, b) for b in ATOM_AOS] for a in ATOM_AOS]
    expected = np.array([[value for value, _ in row] for row in pairs])
    largest = max(scale for row in pairs for _, scale in row)
    expected_two, scale_two = reference(coefficients, s, occupations, IDS_A, IDS_B)
    # float32 c, c, S and sqrt(n/2) give a few eps32 per term; sums and the CPU output are no worse.
    np.testing.assert_allclose(matrix, expected, rtol=0, atol=16 * EPS32 * largest)
    assert matrix.dtype == np.float32
    assert abs(two - expected_two) < 16 * EPS32 * scale_two


# Outputs of commit 30bee36 (before the occupation weighting) for make_data(4) and n = [2, 2, 0, 0].
CLOSED_SHELL = [2.0, 2.0, 0.0, 0.0]
_MATRIX = [[0.4532613456249237, 0.010339012369513512, 0.014017707668244839],
               [0.010339012369513512, 0.07747254520654678, 0.0362485870718956],
               [0.014017707668244839, 0.0362485870718956, 0.9311103820800781]]
GOLDEN = {"cpu": {"matrix": _MATRIX, "two_sel": 0.02435671970670228},
          "gpu": {"matrix": _MATRIX, "two_sel": 0.024356719106435776}}


@pytest.fixture
def one_thread():
    """The order of the two_sel reduction depends on the number of threads."""
    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    yield
    numba.set_num_threads(threads)


@pytest.mark.parametrize("gpu", GPU)
@pytest.mark.parametrize("kind", SOURCES)
def test_closed_shell_is_identical_to_previous_implementation(tmp_path, one_thread, kind, gpu):
    pdb = make_pdb(tmp_path)
    source = make_source(kind, tmp_path, *make_data(4), CLOSED_SHELL)
    matrix = IEDA().matrix(pdb=pdb, gpu=gpu, **source)
    two = IEDA().two_sel(pdb=pdb, gpu=gpu, **SEL, **source)
    golden = GOLDEN["gpu" if gpu else "cpu"]
    expected = np.array(golden["matrix"], dtype=np.float32)
    assert matrix.dtype == np.float32
    if gpu:  # fastmath kernel: the last bits may differ between devices
        np.testing.assert_allclose(matrix, expected, rtol=4 * EPS32, atol=4 * EPS32)
        assert two == pytest.approx(golden["two_sel"], rel=4 * EPS32)
    else:
        np.testing.assert_array_equal(matrix, expected)
        assert two == golden["two_sel"]


@pytest.mark.parametrize("kind", SOURCES)
def test_closed_shell_coefficients_reach_the_kernel_unchanged(tmp_path, monkeypatch, kind):
    coefficients, s = make_data(4)
    seen = []
    kernel = core.matrix_intermolecular_eletron_density_numba

    def spy(**kwargs):
        seen.append(kwargs["mo_coefficients"])
        return kernel(**kwargs)

    monkeypatch.setattr(core, "matrix_intermolecular_eletron_density_numba", spy)
    IEDA().matrix(pdb=make_pdb(tmp_path), **make_source(kind, tmp_path, coefficients, s, CLOSED_SHELL))
    assert seen[0].dtype == np.float32
    np.testing.assert_array_equal(seen[0], coefficients[:2].astype(np.float32))


@pytest.mark.parametrize("gpu", GPU)
@pytest.mark.parametrize("kind", SOURCES)
@pytest.mark.parametrize("occupations", [[2.0, 2.0, 0.5, 0.0], [2.0, 0.0, 2.0, 0.0], [1.98, 1.0, 0.0, 0.5]],
                         ids=["fractional", "zero-in-the-middle", "both"])
def test_weighted_by_occupation(tmp_path, kind, gpu, occupations):
    assert_matches_formula(tmp_path, kind, gpu, *make_data(4), occupations)


@pytest.mark.parametrize("gpu", GPU)
def test_alpha_and_beta_equal_restricted(tmp_path, gpu):
    spatial, s = make_data(3)
    pdb = make_pdb(tmp_path)
    coefficients = np.concatenate([spatial, spatial])
    occupations = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    spins = ["Alpha"] * 3 + ["Beta"] * 3
    unrestricted = make_source("molden", tmp_path, coefficients, s, occupations, spins)
    restricted = make_source("molden", tmp_path, spatial, s, [2.0, 2.0, 0.0])
    _, scale = reference(spatial, s, [2.0, 2.0, 0.0], IDS_A, IDS_B)

    # sqrt(1/2) is rounded in float32, so equality holds only to a few eps32.
    np.testing.assert_allclose(IEDA().matrix(pdb=pdb, gpu=gpu, **unrestricted),
                               IEDA().matrix(pdb=pdb, gpu=gpu, **restricted), rtol=0, atol=32 * EPS32 * scale)
    assert abs(IEDA().two_sel(pdb=pdb, gpu=gpu, **SEL, **unrestricted)
               - IEDA().two_sel(pdb=pdb, gpu=gpu, **SEL, **restricted)) < 32 * EPS32 * scale
    assert_matches_formula(tmp_path, "molden", gpu, coefficients, s, occupations, spins)


@pytest.mark.parametrize("kind", SOURCES)
@pytest.mark.parametrize("method", ["matrix", "two_sel"])
def test_fractional_occupation_is_reported(tmp_path, caplog, kind, method):
    source = make_source(kind, tmp_path, *make_normalised_data(4), [2.0, 1.75, 0.5, 0.0])
    with caplog.at_level(logging.INFO):
        getattr(IEDA(), method)(pdb=make_pdb(tmp_path), **(SEL if method == "two_sel" else {}), **source)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].startswith("2 included MOs")
    assert "occupation 0.50000000" in warnings[0]
    assert "MOs included: 3, sum of occupations (electrons): 4.250000" in caplog.text


@pytest.mark.parametrize("kind", SOURCES)
def test_integer_closed_shell_does_not_warn(tmp_path, caplog, kind):
    source = make_source(kind, tmp_path, *make_normalised_data(4), [2.0, 2.0 - 3e-7, 5e-9, 0.0])
    with caplog.at_level(logging.INFO):
        IEDA().matrix(pdb=make_pdb(tmp_path), **source)

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "MOs included: 2, sum of occupations (electrons): 4.000000" in caplog.text


def test_weighting_does_not_modify_the_aux_arrays(tmp_path):
    source = make_source("aux_fast", tmp_path, *make_data(4), [2.0, 1.0, 0.0, 0.0])
    before = source["aux"].ieda_mo_coefficients.copy()
    first = IEDA().matrix(pdb=make_pdb(tmp_path), **source)
    np.testing.assert_array_equal(source["aux"].ieda_mo_coefficients, before)
    np.testing.assert_array_equal(IEDA().matrix(pdb=make_pdb(tmp_path), **source), first)


def test_orca_parser_keeps_fractional_occupations(tmp_path):
    path = tmp_path / "frac.out"
    path.write_text("\n".join([
        "SHARK INTEGRAL PACKAGE",
        "Number of basis functions                  ...    2",
        "Number of shells                           ...    2",
        "Total time",
        "",
        "ORBITAL ENERGIES",
        "----------------",
        "  NO   OCC          E(Eh)            E(eV)",
        "   0   1.9800      -0.500000       -13.6057",
        "   1   0.5000       0.100000         2.7211",
        "",
        "MOLECULAR ORBITALS",
        "------------------",
        "                  0         1",
        "              -0.50000   0.10000",
        "               1.98000   0.50000",
        "              --------  --------",
        "  0H   1s       0.600000  0.700000",
        "  1H   1s       0.600000 -0.700000",
        "*****",
        ""]))
    orca = OrcaOut()
    orca.read_file(str(path))
    assert [mo.occupation for mo in orca.MOs] == [1.98, 0.5]
