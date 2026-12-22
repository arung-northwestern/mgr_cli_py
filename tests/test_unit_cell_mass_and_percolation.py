"""Per-gram values ignore drawn periodic copies; percolation does not depend on the cell origin."""
from pathlib import Path

import numpy as np
import pytest

from mgr.analyze import update_with_covalent_bonds
from mgr.cif_io import read_cif_to_ase
from mgr.compute import check_percolation_periodic, unit_cell_mass_g

CIFS = Path(__file__).parent / "fixtures" / "cif"


@pytest.mark.parametrize("name", ["ZIF-8-RASPA", "NU-1000_S1", "Cu-BTC"])
@pytest.mark.parametrize("repeat", [1, 2])
def test_mass_ignores_bond_image_atoms(name, repeat):
    atoms = read_cif_to_ase(CIFS / f"{name}.cif")
    bonded = update_with_covalent_bonds(atoms.copy())
    assert len(bonded) > len(atoms)
    expected = atoms.get_masses().sum() * 1.66053906660e-24 * repeat
    assert unit_cell_mass_g(atoms * (repeat, 1, 1)) == pytest.approx(expected, rel=1e-6)
    assert unit_cell_mass_g(bonded * (repeat, 1, 1)) == pytest.approx(expected, rel=1e-6)


def test_percolation_is_origin_independent():
    x, y, z = np.meshgrid(*[np.arange(16)] * 3, indexing="ij")
    channel = ((y - 8) ** 2 + (z - 8) ** 2 < 9).astype(float)
    cavity = channel * ((x > 4) & (x < 12))
    for shift in range(16):
        assert check_percolation_periodic(np.roll(channel, (shift, shift, shift), (0, 1, 2)), 0.5)
        assert not check_percolation_periodic(np.roll(cavity, (shift, shift, shift), (0, 1, 2)), 0.5)
