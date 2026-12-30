"""Bonded and same-residue pairs are removed only inside one chain."""
import numpy as np
import pandas as pd
import pytest

from ieda.ieda import IEDA
from ieda.MOL.PDB import PDB


def make_pdb(path, residues):
    """residues: list of (resname, chain, resseq, icode); two atoms per residue."""
    lines = []
    for resname, chain, resseq, icode in residues:
        names = (" N  ", " CA ") if len(resname) == 3 else (" P  ", " C1'")
        for name in names:
            i = len(lines)
            lines.append(f"ATOM  {i + 1:5d} {name} {resname:>3s} {chain}{resseq:4d}{icode}   "
                         f"{float(i):8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          {name.strip()[0]:>2s}\n")
    path.write_text("".join(lines))
    return PDB(path=str(path))


def ones(pdb):
    n = pdb.data.size
    return pd.DataFrame(np.ones((n, n)))


def block(df, a, b):
    """Values between residues a and b, in both triangles."""
    return np.concatenate([df.values[2*a:2*a+2, 2*b:2*b+2].ravel(), df.values[2*b:2*b+2, 2*a:2*a+2].ravel()])


@pytest.mark.parametrize("method, names", [("remove_nucleic_bond", ("DA", "DC")), ("remove_pep_bond", ("ALA", "GLY"))])
def test_bond_removed_only_inside_the_chain(tmp_path, method, names):
    x, y = names
    # residues 0, 1: chain A 5, 6; residues 2, 3: chain B 5, 6
    pdb = make_pdb(tmp_path / "x.pdb", [(x, "A", 5, " "), (y, "A", 6, " "), (x, "B", 5, " "), (y, "B", 6, " ")])
    df = getattr(IEDA(), method)(df=ones(pdb), pdb=pdb)
    for a, b in ((0, 1), (2, 3)):
        assert np.all(block(df, a, b) == 0)
    for a, b in ((0, 3), (1, 2), (0, 2), (1, 3), (0, 0)):
        assert np.all(block(df, a, b) == 1)


@pytest.mark.parametrize("second", [("DC", "B", 5, " "), ("DC", "A", 5, "A")])
def test_neighbour_residues_with_the_same_number_are_not_merged(tmp_path, second):
    pdb = make_pdb(tmp_path / "x.pdb", [("DA", "A", 5, " "), second])
    assert pdb.data.resinid.tolist() == [0, 0, 1, 1]
    df = IEDA().intramol_remove(df=ones(pdb), pdb=pdb)
    assert np.all(block(df, 0, 0) == 0) and np.all(block(df, 1, 1) == 0)
    assert np.all(block(df, 0, 1) == 1)
