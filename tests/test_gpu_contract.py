"""IEDA.matrix and IEDA.two_sel must honour the same contract with gpu=True and gpu=False."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from numba import cuda

import ieda.core as core
from ieda.ieda import IEDA
from ieda.MOL.PDB import PDB

needs_gpu = pytest.mark.skipif(not cuda.is_available(), reason="no CUDA device available")

# Acceptance criterion for CPU x GPU, per atom pair: max|delta| < TOL.
TOL = 1e-6

# 11 atoms (not a multiple of the 8x8 GPU block), unequal number of AOs per atom.
AO_PER_ATOM = (1, 4, 9, 1, 4, 9, 1, 4, 1, 4, 9)
N_CHAIN_A = 5
SELECTIONS = {"sel_a": "chain A", "sel_b": "chain B"}


def make_pdb(tmp_path):
    lines = []
    for i in range(len(AO_PER_ATOM)):
        chain = "A" if i < N_CHAIN_A else "B"
        lines.append(f"ATOM  {i + 1:5d}  C   ALA {chain}{1 + i // N_CHAIN_A:4d}    "
                     f"{1.5 * i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n")
    path = tmp_path / "synthetic.pdb"
    path.write_text("".join(lines) + "END\n")
    return PDB(str(path))


def make_aux(n_mos, dtype=np.float32, seed=0):
    """AUX-like object with random MOs and a symmetric S with unit diagonal."""
    rng = np.random.default_rng(seed)
    ao_atomindex = np.repeat(np.arange(1, len(AO_PER_ATOM) + 1), AO_PER_ATOM).astype(np.int32)
    n_ao = ao_atomindex.size
    mo = rng.standard_normal((n_mos, n_ao))
    mo /= np.linalg.norm(mo, axis=1, keepdims=True)
    mo *= min(1.0, np.sqrt(n_ao / n_mos))
    noise = rng.uniform(-0.1, 0.1, (n_ao, n_ao))
    s = (noise + noise.T) / 2
    np.fill_diagonal(s, 1.0)
    return SimpleNamespace(ieda_mo_coefficients=mo.astype(dtype), ao_atomindex=ao_atomindex,
                           ieda_s_matrix=s.astype(np.float32))


def reference(ats, ao_atomindex, mo, s):
    """Independent float64 NumPy Mulliken matrix for the atoms in ats."""
    mo, s = np.asarray(mo, np.float64), np.asarray(s, np.float64)
    aos = [np.flatnonzero(ao_atomindex == at) for at in ats]
    return np.array([[2 * np.sum((mo[:, a] @ s[np.ix_(a, b)]) * mo[:, b]) for b in aos] for a in aos])


def reference_two(ids_a, ids_b, mo, s):
    mo, s = np.asarray(mo, np.float64), np.asarray(s, np.float64)
    return float(2 * np.sum((mo[:, ids_a] @ s[np.ix_(ids_a, ids_b)]) * mo[:, ids_b]))


def chain_ao_ids(aux):
    return (np.flatnonzero(aux.ao_atomindex <= N_CHAIN_A),
            np.flatnonzero(aux.ao_atomindex > N_CHAIN_A))


def read_json_matrix(path):
    with open(path) as handle:
        data = json.load(handle)
    return np.array([[data[a][b] for b in data[a]] for a in data])


@pytest.fixture
def fake_gpu(monkeypatch):
    """Stand-in for the core GPU functions, so CI covers the contract."""
    def matrix_gpu(ats, ao_atomindex, mo_coefficients, s_matrix, dtype=np.float32, gpu_id=0):
        return reference(ats, ao_atomindex, mo_coefficients, s_matrix).astype(dtype)

    def two_gpu(ao_ids_a, ao_ids_b, mo_coefficients, s_matrix, gpu_id):
        return reference_two(ao_ids_a, ao_ids_b, mo_coefficients, s_matrix)

    monkeypatch.setattr(core, "matrix_intermolecular_eletron_density_numba_gpu", matrix_gpu)
    monkeypatch.setattr(core, "intermolecular_eletron_density_two_selection_gpu", two_gpu)


@pytest.fixture(params=["fake", pytest.param("cuda", marks=needs_gpu)])
def gpu_backend(request):
    if request.param == "fake":
        request.getfixturevalue("fake_gpu")
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matrix_gpu_matches_cpu(tmp_path, gpu_backend, dtype):
    pdb, aux = make_pdb(tmp_path), make_aux(20, dtype)
    n = len(AO_PER_ATOM)
    cpu = IEDA().matrix(pdb=pdb, aux=aux)
    gpu = IEDA().matrix(pdb=pdb, aux=aux, gpu=True)

    assert np.abs(cpu).max() > 0.1
    assert isinstance(gpu, np.ndarray)
    assert cpu.shape == gpu.shape == (n, n)
    assert gpu.dtype == cpu.dtype == dtype
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=TOL)


def test_cpu_float32_accumulates_in_float64(tmp_path):
    # Float32 accumulation misses TOL here, on a diagonal element of about 8.
    pdb, aux = make_pdb(tmp_path), make_aux(20)
    ats = np.arange(1, len(AO_PER_ATOM) + 1)
    expected = reference(ats, aux.ao_atomindex, aux.ieda_mo_coefficients, aux.ieda_s_matrix)

    np.testing.assert_allclose(IEDA().matrix(pdb=pdb, aux=aux), expected, rtol=0, atol=TOL)


@pytest.mark.parametrize("n_mos", [20, 600], ids=["one-block", "three-blocks"])
def test_two_sel_gpu_matches_cpu(tmp_path, gpu_backend, n_mos):
    pdb, aux = make_pdb(tmp_path), make_aux(n_mos)
    cpu = IEDA().two_sel(pdb=pdb, aux=aux, **SELECTIONS)
    gpu = IEDA().two_sel(pdb=pdb, aux=aux, gpu=True, **SELECTIONS)

    assert abs(cpu) > 0.01
    assert type(cpu) is type(gpu) is float
    assert abs(gpu - cpu) < TOL


@pytest.mark.parametrize("out_format", ["npy", "json"])
def test_matrix_gpu_writes_same_file_as_cpu(tmp_path, gpu_backend, out_format):
    pdb, aux = make_pdb(tmp_path), make_aux(20)
    n = len(AO_PER_ATOM)
    read = np.load if out_format == "npy" else read_json_matrix
    files = {}
    for gpu in (False, True):
        out = tmp_path / f"gpu{int(gpu)}"
        IEDA().matrix(pdb=pdb, aux=aux, gpu=gpu, path_out=str(out), out_format=out_format, write=True)
        files[gpu] = read(f"{out}_matrix_IED_mulliken.{out_format}")

    assert files[False].shape == files[True].shape == (n, n)
    np.testing.assert_allclose(files[True], files[False], rtol=0, atol=TOL)
