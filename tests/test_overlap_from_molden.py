import zipfile
from pathlib import Path

import numpy as np
import pytest

from ieda.QM.molden import Molden
from ieda.QM.overlap_from_molden import overlap_from_molden

BOHR = 0.529177210903
CART = {
    "s": [(0, 0, 0)],
    "p": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    "d": [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
}
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(8)

# Asymmetric system: s, p and d on two centres, unequal contraction lengths.
CENTERS = [(0.0, 0.0, 0.0), (1.1, -0.7, 1.9), (-2.3, 0.4, 0.8)]
SHELLS = [  # (atom, label, exponents, coefficients for normalised primitives)
    (0, "s", [3.1, 0.6], [0.4, 0.7]),
    (0, "p", [1.7, 0.4], [0.5, 0.6]),
    (0, "d", [0.9], [1.0]),
    (1, "d", [1.3, 0.35], [0.45, 0.65]),
    (1, "p", [0.8], [1.0]),
    (2, "s", [0.5], [1.0]),
    (2, "d", [0.7], [1.0]),
    (2, "p", [2.0, 0.3], [0.3, 0.8]),
]
N_AO = sum(len(CART[s[1]]) for s in SHELLS)


def primitive_norm(alpha, label):
    l = "spd".index(label)
    return (2 * alpha / np.pi) ** 0.75 * (4 * alpha) ** (l / 2) / np.sqrt([1, 1, 3][l])


def molden_text(unit="AU", include_norm=True, centers=CENTERS, shells=SHELLS, extra="", n_mo_rows=None):
    scale = 1.0 if unit == "AU" else BOHR
    out = ["[Molden Format]", "[Title]", f"[Atoms] {unit}"]
    for k, xyz in enumerate(centers):
        out.append(f"H {k + 1} 1 " + " ".join(f"{v * scale:.15E}" for v in xyz))
    out.append("[GTO]")
    for atom in range(len(centers)):
        out.append(f"{atom + 1} 0")
        for at, label, alphas, coefs in shells:
            if at == atom:
                out.append(f"{label} {len(alphas)} 1.0")
                for a, c in zip(alphas, coefs):
                    value = c * primitive_norm(a, label) if include_norm and label in "spd" else c
                    out.append(f"{a:.15E} {value:.15E}")
        out.append("")
    if extra:
        out.append(extra)
    n_rows = n_mo_rows or sum(len(CART.get(s[1], [0])) for s in shells)
    out += ["[MO]", "Sym= 1", "Ene= -1.0", "Spin= Alpha", "Occup= 2.0"]
    out += [f"{i + 1} 0.0" for i in range(n_rows)]
    return "\n".join(out) + "\n"


def write(tmp_path, text, name="mol.molden"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def quadrature_overlap():
    """Slow, obvious reference by Gauss-Hermite quadrature (independent of the kernel)."""
    funcs = []
    for atom, label, alphas, coefs in SHELLS:
        for lmn in CART[label]:
            cross = np.sqrt(3.0) if label == "d" and max(lmn) == 1 else 1.0
            c = [cross * co * primitive_norm(a, label) for a, co in zip(alphas, coefs)]
            funcs.append((np.array(CENTERS[atom]), lmn, alphas, c))
    S = np.zeros((len(funcs), len(funcs)))
    for i, (A, la, aa, ca) in enumerate(funcs):
        for j, (B, lb, bb, cb) in enumerate(funcs):
            for a, x in zip(aa, ca):
                for b, y in zip(bb, cb):
                    p = a + b
                    value = x * y * np.exp(-a * b / p * np.sum((A - B) ** 2))
                    for d in range(3):
                        t = NODES / np.sqrt(p) + (a * A[d] + b * B[d]) / p
                        value *= np.sum(WEIGHTS * (t - A[d]) ** la[d] * (t - B[d]) ** lb[d]) / np.sqrt(p)
                    S[i, j] += value
    return S


@pytest.fixture(scope="module")
def reference():
    return quadrature_overlap()


def test_matches_quadrature_with_s_p_d_on_three_centres(tmp_path, reference):
    S = overlap_from_molden(write(tmp_path, molden_text()))
    assert S.dtype == np.float64 and S.shape == (N_AO, N_AO)
    # Exact quadrature; only float64 rounding of sums of a few terms.
    np.testing.assert_allclose(S, reference, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(S, S.T)


def test_small_chunks_give_the_same_matrix(tmp_path, monkeypatch, reference):
    monkeypatch.setattr("ieda.QM.overlap_from_molden._CHUNK_PRIMITIVE_PAIRS", 1)
    S = overlap_from_molden(write(tmp_path, molden_text()))
    np.testing.assert_allclose(S, reference, rtol=0, atol=1e-12)


def test_unit_norm_of_normalised_primitives(tmp_path):
    shells = [(0, "s", [0.7], [1.0]), (0, "p", [0.7], [1.0]), (0, "d", [0.7], [1.0])]
    S = overlap_from_molden(write(tmp_path, molden_text(shells=shells, centers=CENTERS[:1])))
    np.testing.assert_allclose(np.diag(S), 1.0, rtol=0, atol=1e-14)
    # Analytic: <xx|yy> = 1/3 for normalised cartesian d on one centre.
    np.testing.assert_allclose(S[4, 5], 1.0 / 3.0, rtol=0, atol=1e-14)


def test_normalisation_flag(tmp_path, reference):
    path = write(tmp_path, molden_text(include_norm=False))
    S = overlap_from_molden(path, coefficients_include_normalization=False)
    np.testing.assert_allclose(S, reference, rtol=0, atol=1e-12)


def test_angstrom_and_zip(tmp_path, reference):
    path = write(tmp_path, molden_text(unit="Angs"))
    np.testing.assert_allclose(overlap_from_molden(path), reference, rtol=0, atol=1e-12)
    archive = tmp_path / "mol.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(path, "mol.molden")
    np.testing.assert_allclose(overlap_from_molden(archive), reference, rtol=0, atol=1e-12)


def test_order_matches_the_ieda_molden_reader(tmp_path):
    path = write(tmp_path, molden_text())
    molden = Molden()
    molden.read_file(path)
    expected = [atom + 1 for atom, label, _, _ in SHELLS for _ in CART[label]]
    assert molden.get_ao_atomindex() == expected
    assert overlap_from_molden(path).shape[0] == len(expected)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"extra": "[5D]"}, "Spherical"),
        ({"shells": [(0, "f", [1.0], [1.0])]}, "not supported"),
        ({"shells": [(0, "sp", [1.0], [1.0])]}, "not supported"),
        ({"unit": "nm"}, "unit"),
        ({"n_mo_rows": N_AO - 1}, "first MO"),
    ],
)
def test_rejects_unsupported_input(tmp_path, kwargs, message):
    path = write(tmp_path, molden_text(**kwargs))
    with pytest.raises(ValueError, match=message):
        overlap_from_molden(path)


def read_multiwfn(path):
    """Multiwfn intmat.txt inside a zip: lower triangle in blocks of 5 columns."""
    rows, cols = {}, []
    with zipfile.ZipFile(path) as zf:
        text = zf.read(zf.namelist()[0]).decode()
    for line in text.splitlines():
        if "Eigenvalues" in line:
            break
        t = line.split()
        if not t or "*" in line:
            continue
        if line.startswith("      "):
            cols = [int(x) - 1 for x in t]
        else:
            rows.setdefault(int(t[0]) - 1, {}).update(zip(cols, map(float, t[1:])))
    S = np.full((len(rows), len(rows)), np.nan)
    for i, row in rows.items():
        for j, value in row.items():
            S[i, j] = S[j, i] = value
    assert not np.isnan(S).any()
    return S


def test_2luf_matches_multiwfn():
    folder = Path(__file__).parents[1] / "benchmarks" / "2LUF" / "xTB"
    if not (folder / "molden.zip").exists():
        pytest.skip("2LUF benchmark files not present")
    S = overlap_from_molden(folder / "molden.zip")
    assert S.shape == (766, 766)
    # Multiwfn prints 6 significant digits, |S| <= 1: rounding is at most 5e-6.
    np.testing.assert_allclose(S, read_multiwfn(folder / "intmat.zip"), rtol=0, atol=1e-5)
