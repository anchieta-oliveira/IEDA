from pathlib import Path

import numpy as np
import pytest

from ieda.ieda import IEDA
from ieda.MOL.PDB import PDB
from ieda.pipeline import Pipeline
from ieda.QM.molden import Molden
from ieda.QM.overlap_matrix import OverlapMatrix
from test_overlap_from_molden import read_multiwfn

BENCH = Path(__file__).parents[1] / "benchmarks" / "2LUF"
PDB_FILE = str(BENCH / "2luf_ph74.pdb")
MOLDEN = str(BENCH / "xTB" / "molden.zip")
SMATRIX = BENCH / "xTB" / "intmat.zip"

H2_PDB = (
    "ATOM      1  H1  HYD A   1       0.000   0.000   0.000  1.00  0.00           H  \n"
    "ATOM      2  H2  HYD B   2       0.000   0.000   0.741  1.00  0.00           H  \n"
    "END\n"
)
ALPHA = 0.5
DISTANCE = 1.4  # bohr


def h2_files(tmp_path, coefficient, shell="s", n_ao=2):
    """H2 with one primitive per atom and the bonding MO c(1, 1) doubly occupied."""
    overlap = np.exp(-ALPHA * DISTANCE**2 / 2)
    c = 1 / np.sqrt(2 * (1 + overlap))
    lines = ["[Molden Format]", "[Title]", "[Atoms] AU", "H 1 1 0.0 0.0 0.0", f"H 2 1 0.0 0.0 {DISTANCE}", "[GTO]"]
    for atom in (1, 2):
        lines += [f"{atom} 0", f"{shell} 1 1.0", f"{ALPHA} {coefficient:.15E}", ""]
    lines += ["[MO]", "Sym= 1", "Ene= -1.0", "Spin= Alpha", "Occup= 2.0"]
    lines += [f"{i + 1} {c:.15E}" for i in range(n_ao)]
    lines += ["Sym= 2", "Ene= 1.0", "Spin= Alpha", "Occup= 0.0"]
    lines += [f"{i + 1} 0.0" for i in range(n_ao)]
    (tmp_path / "h2.molden").write_text("\n".join(lines) + "\n")
    (tmp_path / "h2.pdb").write_text(H2_PDB)
    s = OverlapMatrix(matrix=[[1.0, overlap], [overlap, 1.0]])
    return str(tmp_path / "h2.pdb"), str(tmp_path / "h2.molden"), s


@pytest.mark.parametrize("coefficient", [1.0, (2 * ALPHA / np.pi) ** 0.75], ids=["molden", "xtb"])
def test_both_normalisation_conventions(tmp_path, coefficient):
    pdb, path, s = h2_files(tmp_path, coefficient)
    molden = Molden()
    molden.read_file(path)
    ied = IEDA()
    selections = {"sel_a": "chain A", "sel_b": "chain B"}
    expected = ied.two_sel(pdb=PDB(pdb), molden=molden, Smatrix=s, **selections)
    assert expected > 0.1
    assert ied.two_sel(pdb=PDB(pdb), molden=molden, **selections) == pytest.approx(expected, abs=1e-6)
    np.testing.assert_allclose(
        ied.matrix(pdb=PDB(pdb), molden=molden),
        ied.matrix(pdb=PDB(pdb), molden=molden, Smatrix=s), rtol=0, atol=1e-6,
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [({"coefficient": 5.0}, "unit diagonal"), ({"coefficient": 1.0, "shell": "f", "n_ao": 14}, "not supported")],
)
def test_raises_instead_of_using_a_wrong_s(tmp_path, kwargs, message):
    pdb, path, _ = h2_files(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=f"{message}.*smatrix"):
        Pipeline().two_sel(sel_a="chain A", sel_b="chain B", pdb=pdb, qm_sof="molden", qm=path)


def test_raises_without_file_or_s():
    with pytest.raises(ValueError, match="not read from a file"):
        IEDA()._IEDA__get_molden_s_matrix(molden=Molden(), Smatrix=OverlapMatrix())


@pytest.mark.parametrize("qm_sof", ["xTB", "molden"])
def test_2luf_pipeline_matches_multiwfn(qm_sof):
    computed = Pipeline().matrix(pdb=PDB_FILE, qm_sof=qm_sof, qm=MOLDEN, write=False)
    molden = Molden()
    molden.read_file(MOLDEN)
    reference = IEDA().matrix(pdb=PDB(PDB_FILE), molden=molden, Smatrix=OverlapMatrix(matrix=read_multiwfn(SMATRIX)))
    assert np.abs(reference).max() > 0.1
    # The Multiwfn file has 6 significant digits.
    np.testing.assert_allclose(computed, reference, rtol=0, atol=1e-4)
