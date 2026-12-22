"""Percolation history must see the periodic pore graph that PLD and SA/Vol use."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "mgr_src", ROOT / "python_cli", ROOT):
    sys.path.insert(0, str(p))

pytest.importorskip("mgrcli_rust")


def test_history_reaches_pld_when_channels_only_connect_across_the_boundary():
    from ase import Atoms
    from mgr.winding_percolation import percolation_all_axes_winding
    from mgrcli.textural_analysis import compute_pld_analysis_full

    # One pore in the cell (label 1) and its image in the next cell (label 2, outside the cell).
    dgrid = np.full((11, 11, 11), 3.0, dtype=np.float32)
    seg = {
        "dgrid": dgrid,
        "regions": np.ones(dgrid.shape, dtype=int),
        "unique_regions": np.array([1]),
        "all_maxima": np.array([[5, 5, 5], [16, 5, 5]]),
        "maxima_info": np.array([[1, 5, 5, 5, 0, 0, 0], [2, 5, 5, 5, 1, 0, 0]]),
        "maxima_pbc_dict": {(5, 5, 5): 1},
        "connections": [[(1, 2), True, "periodic", [np.array([10.0, 5.0, 5.0])], [2.0]]],
    }
    atoms = Atoms("C", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    out = compute_pld_analysis_full(
        seg, atoms, spacing=1.0, mask_thickness=0.05, h=0.2,
        threshold_abs=1.5, min_distance=1.5, extra_padding=5.0,
    )
    assert out["pld"] == pytest.approx(4.0)
    radii = [float(r) for r, _ in out["percolation_history"]]
    assert radii and radii[-1] == pytest.approx(out["pld"] / 2, abs=0.05)
    axes, _, _ = percolation_all_axes_winding(seg, 1.0)
    assert axes["x"] and not axes["y"] and not axes["z"]
