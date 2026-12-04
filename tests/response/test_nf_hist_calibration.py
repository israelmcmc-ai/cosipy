"""Measured-space integration and calibration of the relative histogram builder."""
from unittest.mock import Mock

import astropy.units as u
import numpy as np
import pytest
from histpy import Axis, Axes, HealpixAxis, Histogram
from scoords import SpacecraftFrame

import cosipy
if not cosipy.with_ml:
    pytest.skip("Optional ML dependencies are required", allow_module_level=True)

from cosipy.polarization import PolarizationAxis, StereographicConvention
from cosipy.response.relative_coordinates import RelativeCDSCoordinates
from cosipy.response.scripts.IRFRelativeHist.relative_hist_irf_from_nf_response import (
    _calibrate_slice, build_relative_hist_irf,
)


@pytest.mark.parametrize("calibrate", [False, True])
def test_write_bounded_irf(tmp_path, calibrate):
    convention = StereographicConvention()
    axes = Axes([
        HealpixAxis(nside=1, scheme="ring", coordsys=SpacecraftFrame(), label="NuLambda"),
        Axis([180, 220] * u.keV, label="Ei"),
        Axis([-1, -.5, -.25, 0, .25, .5], label="Epsilon"),
        Axis([0, .4, 1.2, np.pi] * u.rad, label="Phi"),
        Axis([-np.pi, -.8, 0, .5, np.pi] * u.rad, label="Theta"),
        PolarizationAxis([0, 90, 270] * u.deg, convention=convention, label="Zeta"),
    ])
    response = Mock(is_polarized=False, measured_bounds=((110, 230), (.1, 1.3)))
    response.evaluate_effective_area.side_effect = lambda ctx: np.full(len(ctx), 8.)

    def density(ctx, events):
        em, phi, lon, colat = events.numpy().T
        assert np.all((em > 110) & (em < 230) & (phi > .1) & (phi < 1.3))
        az, pol = ctx[0, :2].numpy()
        cos_geo = np.sin(pol)*np.sin(colat)*np.cos(az-lon) + np.cos(pol)*np.cos(colat)
        assert np.all(np.abs(cos_geo) < 1)  # no clipped centers on either pole
        return np.ones(len(em))
    response.evaluate_density.side_effect = density

    def sample(ctx):
        az, pol = ctx[0, :2].numpy().astype(float)
        direction = [np.sin(pol)*np.cos(az), np.sin(pol)*np.sin(az), np.cos(pol)]
        rel = RelativeCDSCoordinates(np.array(direction), convention)
        phi = np.array([.2, .6, .2, .6])
        arm = np.array([-.1, .2, .1, -.2])
        # Last event lies outside the target Zeta grid. The third event wraps to 220 degrees.
        x, y, z = rel.to_cds(phi + arm, np.deg2rad([20, 130, -140, -35]))
        events = np.column_stack(([120, 180, 220, 180], phi, np.arctan2(y, x), np.arctan2(np.hypot(x, y), z)))
        return events[np.arange(len(ctx)) % 4]
    response.sample_density.side_effect = sample
    path = build_relative_hist_irf(response, axes, tmp_path / "irf.h5", grid_batch_size=64,
                                   show_progress=False, calibration_samples=256 if calibrate else 0)
    values = Histogram.open(path, "IRF").contents.to_value(u.cm**2)
    assert np.all(values[:, :, [0, -1]] == 0)  # measured-energy cuts
    assert np.all(values[:, :, :, 0, 0] == 0)  # phi + ARM < 0
    assert np.all(values >= 0)
    for table in values[:, 0]:
        if calibrate:
            for i, counts in enumerate(([0, 1, 1, 1, 0], [2, 1, 0], [0, 1, 2, 0], [1, 2])):
                marginal = table.sum(axis=tuple(j for j in range(4) if j != i))
                np.testing.assert_allclose(marginal, 8 * np.array(counts) / 4, atol=1e-6)
        else:
            # Constant density, analytic integral of sin(geo) over [0, pi].
            # This tests clipped widths and partial CDS cells, including both poles.
            expected = 8 * np.array([0, 40, 50, 30, 0]) * (1.3 - .1) * 2 * (1.5 * np.pi)
            np.testing.assert_allclose(table.sum(axis=(1, 2, 3)), expected, rtol=1e-6)
    response.shutdown_compute_pool.assert_called_once()
    if not calibrate:
        response.sample_density.assert_not_called()


def test_calibration_of_correlated_marginals():
    table = np.random.default_rng(42).lognormal(sigma=2, size=(4, 3, 2, 3))
    counts = [np.array(c) for c in [[0, 20, 40, 40], [10, 30, 60], [80, 20], [30, 30, 40]]]
    _calibrate_slice(table, counts, 100)
    for i, target in enumerate(counts):
        actual = table.sum(axis=tuple(j for j in range(4) if i != j))
        np.testing.assert_allclose(actual, target / 100, atol=1e-8, rtol=0)
    table[2] = 0
    with pytest.raises(ValueError, match="unsupported Epsilon bin"):
        _calibrate_slice(table, counts, 100)


@pytest.mark.parametrize("observed, expected", [
    # One rare bin has one draw; the other has none.
    ([0, 1, 0, 0, 3, 4], [0, 31/256, 1/32, 0, 93/256, 31/64]),
    # Both rare bins have zero draws; reserve their combined mass.
    ([0, 0, 0, 2, 2, 4], [0, 1/32, 1/32, 15/64, 15/64, 15/32]),
])
def test_only_empty_subcount_marginals_keep_midpoint(observed, expected):
    # Eight of 64 draws are in-grid. Midpoint expectations on epsilon are
    # 0, 1/4, 1/4, 1, 5/2 and 4 draws. The correlated angular projection also
    # changes during calibration.
    midpoint = np.array([0, 1/32, 1/32, 1/8, 5/16, 1/2])
    phi_fraction = np.array([.5, .75, .25, .5, .75, .25])
    table = np.column_stack((midpoint * phi_fraction, midpoint * (1 - phi_fraction)))[:, :, None, None]
    _calibrate_slice(table, [np.array(observed), np.array([6, 2]), np.array([8]), np.array([8])], 64)
    np.testing.assert_allclose(table.sum(axis=(1, 2, 3)), np.array(expected) * (8/64), atol=1e-9)
    np.testing.assert_allclose(table.sum(axis=(0, 2, 3)), np.array([6, 2]) / 64)
