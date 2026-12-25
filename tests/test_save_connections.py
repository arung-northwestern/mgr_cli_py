"""Saved results hold every window, also when two regions share several."""

import numpy as np

from mgrcli.cli import MCLI

CONNECTIONS = [
    (np.array([1, 2]), False, "internal", np.array([[1.0, 2.0, 3.0]]), np.array([0.9])),
    (
        np.array([1, 3]),
        True,
        "periodic",
        np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        np.array([1.1, 0.4]),
    ),
]


def _round_trip(connections, path):
    # The methods used here need no instance state.
    cli = MCLI.__new__(MCLI)
    cli.save_results_numpy({"connections": connections, "isovalue": 0.0}, path)
    return cli.load_results_file(path)["connections"]


def _check(before, after):
    assert len(after) == len(before)
    for a, b in zip(before, after):
        assert np.array_equal(a[0], b[0])
        assert (a[1], a[2]) == (b[1], b[2])
        assert np.array_equal(a[3], b[3])
        assert np.array_equal(a[4], b[4])


def test_regions_that_share_different_numbers_of_windows(tmp_path):
    _check(CONNECTIONS, _round_trip(CONNECTIONS, tmp_path / "ragged.npz"))


def test_one_window_each(tmp_path):
    _check(CONNECTIONS[:1] * 2, _round_trip(CONNECTIONS[:1] * 2, tmp_path / "even.npz"))
