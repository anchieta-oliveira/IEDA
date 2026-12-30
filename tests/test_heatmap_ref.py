"""plot_heatmap_ref selects residues by |net IED|: the IED is a signed quantity."""
import numpy as np
import pandas as pd
import pytest

from ieda.ieda import IEDA
from ieda.MOL.PDB import PDB


@pytest.fixture
def system(tmp_path):
    """Reference (chain A) and three residues of chain B: net IED +0.4, -0.4 and 0.02 e."""
    lines = []
    for i, (chain, resseq) in enumerate((("A", 1), ("B", 10), ("B", 20), ("B", 30))):
        lines.append(f"ATOM  {i + 1:5d}  CA  ALA {chain}{resseq:4d}    {float(i):8.3f}{0.0:8.3f}{0.0:8.3f}"
                     f"{1.0:6.2f}{0.0:6.2f}           C\n")
    path = tmp_path / "x.pdb"
    path.write_text("".join(lines))
    values = np.zeros((4, 4))
    values[0, 1:] = values[1:, 0] = [0.4, -0.4, 0.02]
    return PDB(path=str(path)), pd.DataFrame(values)


@pytest.mark.parametrize("cutoff, expected", [
    (0.1, ["ALA 10 B", "ALA 20 B"]),
    (0.0, ["ALA 10 B", "ALA 20 B", "ALA 30 B"]),
])
def test_negative_residues_are_kept(system, monkeypatch, cutoff, expected):
    pdb, df = system
    shown = []
    monkeypatch.setattr(IEDA, "plot_multiple_heatmaps", lambda self, dfs, names, **kwargs: shown.extend(names))
    IEDA().plot_heatmap_ref(df=df, ref="chain A", ref_b="chain B", pdb=pdb, cutoff=cutoff)
    assert shown == expected


@pytest.mark.parametrize("multi_file, n_files", [(True, 2), (False, 1)])
def test_negative_residue_is_drawn(system, tmp_path, monkeypatch, multi_file, n_files):
    pdb, df = system
    monkeypatch.chdir(tmp_path)
    IEDA().plot_heatmap_ref(df=df, ref="chain A", ref_b="chain B", pdb=pdb, cutoff=0.1,
                            multi_file=multi_file, figsize=(4, 4), figname="fig")
    assert len(list(tmp_path.glob("*.png"))) == n_files


def test_values_belong_to_the_labelled_residue(system, monkeypatch):
    """ref_b does not start at the first atom: its columns must still be its own."""
    pdb, df = system
    shown = {}
    monkeypatch.setattr(IEDA, "plot_multiple_heatmaps",
                        lambda self, dfs, names, **kwargs: shown.update(zip(names, (d.values.item() for d in dfs))))
    IEDA().plot_heatmap_ref(df=df, ref="chain A", ref_b="chain B", pdb=pdb)
    assert shown == {"ALA 10 B": 0.4, "ALA 20 B": -0.4, "ALA 30 B": 0.02}


def test_nothing_above_the_cutoff_warns(system, tmp_path, monkeypatch, caplog):
    pdb, df = system
    monkeypatch.chdir(tmp_path)
    IEDA().plot_heatmap_ref(df=df, ref="chain A", ref_b="chain B", pdb=pdb, cutoff=5, figname="fig")
    assert "No residue to plot" in caplog.text
    assert not list(tmp_path.glob("*.png"))
