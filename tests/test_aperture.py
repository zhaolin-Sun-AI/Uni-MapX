import numpy as np
import pytest

from tests.rig import rig
from uni_mapx.grasp import aperture


def test_width_and_angle_limit():
    def measure(deg):
        a = np.deg2rad(deg)
        return aperture([np.sin(a), 0, np.cos(a)], 100, 60, 82, [0, 0, -1], 1)

    assert measure(90)["radial_clearance_mm"] == -10
    assert measure(180)["radial_clearance_mm"] == 10
    assert measure(0)["axial_half_extent_mm"] == 50
    threshold = measure(0)["max_tilt_deg"]
    assert measure(threshold - .01)["centered_fit"]
    assert not measure(threshold + .01)["centered_fit"]


def test_direction_and_degenerate_shapes():
    a = [1, 2, 3]
    assert aperture(a, 30, 30, 30, a, 0)["max_tilt_deg"] == 90
    assert aperture(a, 30, 30, 30, a, 1)["max_tilt_deg"] is None
    for args in [([0, 0, 0], 30, 30), (a, 10, 30), (a, np.nan, 10)]:
        with pytest.raises(ValueError):
            aperture(*args, 30, a, 0)


def test_rotation_matches_rigid_transfer_without_actions():
    with rig() as c:
        n = c.bridge.step_count
        pick = (83, 15, -27)
        release = (30, 73, 17)
        axis = [1., 2., -6.]
        v = c.kin.pyr_to_R(*pick) @ c.kin.pyr_to_R(*release).T @ axis
        d = c.aperture_fit(v, 80, 18, 24, axis=axis, pick_pyr=pick, release_pyr=release)
        assert d["centered_fit"] and d["tilt_from_bore_deg"] == 0
        assert d["seating_verified"] is None and d["axial_half_extent_mm"] == 40
        with pytest.raises(ValueError):
            c.aperture_fit(v, 80, 18, 24, pick_pyr=pick)
        assert "aperture_fit" in str(c.help("aperture_fit"))
        assert c.bridge.step_count == n
