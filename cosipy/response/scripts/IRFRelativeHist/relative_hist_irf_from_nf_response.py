#!/usr/bin/env python
# coding: UTF-8

"""
Build the HDF5 input expected by IRFRelativeHistUnpolarized.from_h5() out of
an UnpolarizedNFFarFieldInstrumentResponseFunction (the neural-network / flow
based response).

IRFRelativeHistUnpolarized stores a 6D histogram (NuLambda, Ei, Epsilon, Phi,
Theta, Zeta) whose *contents* are per-bin effective area (cm^2); at load time
it divides those contents by each bin's phase-space volume to get the
differential effective area it actually interpolates on (see
IRFRelativeHistUnpolarized.__init__ and its docstring).

For each incident direction and energy, the midpoint fill multiplies the NN
density by the bin's measured-energy width, CDS phase-space volume and
effective area. It uses the overlap with the model's measured-energy and
scattering-angle cuts. Where a bin crosses the physical CDS boundary
(0 < Phi + Theta < pi), it integrates the density at two Gauss nodes in
each angular dimension over the physical region. Empty overlaps have zero
area. Interior bins retain the midpoint approximation.

With --calibrate, draw joint NN events at each (NuLambda, Ei) center and
iteratively scale the four measured-axis marginals of the midpoint table.
On each axis, an empty sample bin keeps its normalized midpoint probability
if the midpoint predicts fewer than one in-grid draw. All other bins share
the remaining probability in proportion to their observed counts.
The targets apply to cell masses before any downstream density interpolation.

The grid is defined by the axes of a template HDF5 histogram. The command
line can replace its Ei and Epsilon edges. The Python entry point also
accepts a custom Axes object. For the Discover GPU example and the 20 Ei /
26 Epsilon bin configuration, see discover_nf_hist.sbatch next to this file.

Total effective area (`aeff`)
------------------------------
IRFRelativeHistUnpolarized accepts an optional `aeff` argument: a separate
2D (NuLambda, Ei) histogram used as the total effective area instead of
projecting it out of the full 6D histogram. Since the total effective area
only requires NFResponse.evaluate_effective_area() (no density model calls),
it is far cheaper to evaluate than the full differential response, and is
therefore often worth building on its own, finer grid.
build_relative_hist_aeff() builds that standalone histogram, by default
under an "AEFF" HDF5 group; the command line writes this finer grid
alongside the calibrated or midpoint IRF. IRFRelativeHistUnpolarized.from_h5()
loads both groups automatically.
"""

import argparse
import logging
from pathlib import Path
from typing import List, Optional, Union

import h5py
import numpy as np
import torch

import astropy.units as u

from histpy import Histogram, Axes, Axis, HealpixAxis
from scoords import SpacecraftFrame

from cosipy.response.ml.NFResponse import NFResponse
from cosipy.response.relative_coordinates import RelativeCDSCoordinates

logger = logging.getLogger(__name__)

_EXPECTED_LABELS = ['NuLambda', 'Ei', 'Epsilon', 'Phi', 'Theta', 'Zeta']


def _to_value(quantity_like, unit=None):
    """Like Quantity.to_value(), but also accepts plain arrays/PolarizationAngle."""

    if hasattr(quantity_like, 'angle'):
        # PolarizationAngle (e.g. PolarizationAxis.centers/.edges)
        quantity_like = quantity_like.angle

    if hasattr(quantity_like, 'to_value'):
        return quantity_like.to_value(unit) if unit is not None else quantity_like.to_value(u.dimensionless_unscaled)

    return np.asarray(quantity_like, dtype=float)


def axes_from_h5_template(template_path: Union[str, Path]) -> Axes:
    """
    Load the NuLambda/Ei/Epsilon/Phi/Theta/Zeta axes (bin edges, healpix
    nside, Zeta polarization convention, units -- everything except the
    contents) from an existing IRFRelativeHistUnpolarized-compatible HDF5
    file, to reuse as the target grid for build_relative_hist_irf().

    Parameters
    ----------
    template_path : str or Path
        Path to an HDF5 file with an "IRF" group holding a 6D histogram with
        axes ['NuLambda', 'Ei', 'Epsilon', 'Phi', 'Theta', 'Zeta'].
    """

    with h5py.File(template_path, "r") as h5:
        axes = Axes.open(h5["IRF/axes"])
    _validate_axes(axes)
    return axes


def _validate_axes(axes: Axes):
    if not np.array_equal(axes.labels, _EXPECTED_LABELS):
        raise ValueError(f"axes labels must be {_EXPECTED_LABELS}, got {list(axes.labels)}")

    if not isinstance(axes['NuLambda'], HealpixAxis):
        raise ValueError("NuLambda axis must be a HealpixAxis")

    if not isinstance(axes['NuLambda'].coordsys, SpacecraftFrame):
        raise ValueError("NuLambda axis must be defined in the spacecraft frame")

    zeta_axis = axes['Zeta']
    if not hasattr(zeta_axis, 'convention'):
        raise ValueError("Zeta axis must be a PolarizationAxis")

    if not isinstance(zeta_axis.convention.frame, SpacecraftFrame):
        raise ValueError("Zeta axis polarization convention must be defined in the spacecraft frame")


def _angular_nodes(phi_edges, arm_edges, zeta_edges, phi_limits):
    """Physical quadrature nodes, flattened CDS bin indices and solid-angle weights."""
    phi_edges = np.clip(phi_edges, max(0., phi_limits[0]), min(np.pi, phi_limits[1]))
    zeta = (zeta_edges[:-1] + zeta_edges[1:]) / 2
    # Gauss-Legendre nodes on [0, 1], each with weight 1/2.
    gauss = (1 + np.array([-1., 1.]) / np.sqrt(3)) / 2
    nodes = []
    for i, (phi_lo, phi_hi) in enumerate(zip(phi_edges[:-1], phi_edges[1:])):
        for j, (arm_lo, arm_hi) in enumerate(zip(arm_edges[:-1], arm_edges[1:])):
            low, high = max(phi_lo, -arm_hi), min(phi_hi, np.pi - arm_lo)
            if high <= low:
                continue
            volume = RelativeCDSCoordinates.get_relative_cds_phase_space(phi_lo, phi_hi, arm_lo, arm_hi, 0., 1.)
            if phi_lo + arm_lo >= 0 and phi_hi + arm_hi <= np.pi:
                phi = np.array([(phi_lo + phi_hi) / 2])
                geo = phi + (arm_lo + arm_hi) / 2
                weights = np.array([volume])
            else:
                phi = low + (high - low) * gauss
                arm_low = np.maximum(arm_lo, -phi)
                width = np.minimum(arm_hi, np.pi - phi) - arm_low
                geo = (phi + arm_low)[:, None] + width[:, None] * gauss
                weights = (width[:, None] * np.sin(geo)).ravel()
                # Integrate a constant exactly using the analytic clipped volume.
                weights *= volume / weights.sum()
                phi, geo = np.repeat(phi, 2), geo.ravel()
            for kin, angle, weight in zip(phi, geo, weights):
                nodes.append((i * (len(arm_edges) - 1) + j, kin, angle, weight))

    pairs, phi, geo, weights = np.asarray(nodes).reshape(-1, 4).T
    bins = pairs.astype(int)[:, None] * len(zeta) + np.arange(len(zeta))
    return (bins.ravel(), np.repeat(phi, len(zeta)), np.repeat(geo, len(zeta)),
            np.tile(zeta, len(pairs)), (weights[:, None] * np.diff(zeta_edges)).ravel())


def _midpoint_slice(response, photon, eps_edges, energy_limits, angular, cds_shape, batch_size):
    """Integrate the conditional density over the represented measured space."""
    bins, phi, lon, colat, weights = angular
    energy = photon[2].item()
    em = np.clip(energy * (1 + eps_edges), *energy_limits)
    widths = np.diff(em)
    centers = (em[:-1] + em[1:]) / 2
    active = np.flatnonzero(widths > 0)
    n_cds = int(np.prod(cds_shape))
    table = np.zeros((len(widths), n_cds))
    n = len(active) * len(bins)
    for start in range(0, n, batch_size):
        eps, k = np.divmod(np.arange(start, min(start + batch_size, n)), len(bins))
        eps = active[eps]
        source = torch.as_tensor(np.column_stack((centers[eps], phi[k], lon[k], colat[k])),
                                 dtype=torch.float32)
        density = np.asarray(response.evaluate_density(photon.repeat(len(k), 1), source))
        if not np.all(np.isfinite(density)) or np.any(density < 0):
            raise ValueError("Invalid NN density at a physical quadrature node")
        np.add.at(table, (eps, bins[k]), density * widths[eps] * weights[k])
    return table.reshape(len(widths), *cds_shape)


def _sample_marginals(response, photon, relative, edges, samples, batch_size):
    """Count the same accepted joint draws in each of the four histograms."""
    counts = [np.zeros(len(edge) - 1, dtype=int) for edge in edges]
    for start in range(0, samples, batch_size):
        size = min(batch_size, samples - start)
        em, phi, lon, colat = np.asarray(response.sample_density(photon.repeat(size, 1)), dtype=float).T
        direction = np.array([np.sin(colat) * np.cos(lon), np.sin(colat) * np.sin(lon), np.cos(colat)])
        geo, az = relative.to_relative(direction)
        zeta = (az.rad - edges[3][0]) % (2 * np.pi) + edges[3][0]
        coords = (em / photon[2].item() - 1, phi, geo.rad - phi, zeta)
        inside = np.logical_and.reduce([(x >= e[0]) & (x <= e[-1]) for x, e in zip(coords, edges)])
        for marginal, x, edge in zip(counts, coords, edges):
            marginal += np.histogram(x[inside], edge)[0]
    return counts


def _calibrate_slice(table, counts, samples):
    """Iterative proportional fitting of cell masses, retaining the in-grid efficiency."""
    retained = counts[0].sum()
    if retained == 0:
        raise ValueError("No calibration draws landed in the grid; increase calibration_samples")
    table /= table.sum()
    axes = [tuple(j for j in range(4) if j != i) for i in range(4)]
    # Set all targets from the original midpoint table, before the first sweep.
    targets = []
    for i, (ax, observed) in enumerate(zip(axes, counts)):
        target = table.sum(axis=ax)
        if np.any((target == 0) & (observed > 0)):
            raise ValueError(f"NN samples hit an unsupported {_EXPECTED_LABELS[i+2]} bin")
        keep_midpoint = (target * retained < 1) & (observed == 0)
        adjustable = ~keep_midpoint
        target[adjustable] = target[adjustable].sum() * (observed[adjustable] / retained)
        targets.append(target)

    for _ in range(1000):
        for i, (ax, target) in enumerate(zip(axes, targets)):
            marginal = table.sum(axis=ax)
            if np.any((marginal == 0) & (target > 0)):
                raise ValueError(f"NN samples hit an unsupported {_EXPECTED_LABELS[i+2]} bin")
            ratio = np.divide(target, marginal, out=np.zeros_like(target), where=marginal > 0)
            table *= np.expand_dims(ratio, ax)
        if all(np.max(np.abs(table.sum(axis=ax) - target)) < 1e-8 for ax, target in zip(axes, targets)):
            table *= retained / samples
            return
    raise RuntimeError("Measured-axis calibration did not converge after 1000 cycles")


def _evaluate_effective_area_grid(nf_response: NFResponse,
                                  nulambda_lon_rad: np.ndarray,
                                  nulambda_colat_rad: np.ndarray,
                                  ei_centers_keV: np.ndarray,
                                  grid_batch_size: int) -> np.ndarray:
    """
    Evaluate NFResponse.evaluate_effective_area() on the full outer product
    of a set of NuLambda pixel (lon, colatitude) pairs and Ei bin centers,
    in grid_batch_size-sized chunks. Shared by build_relative_hist_irf()
    (Step 1) and build_relative_hist_aeff().

    Returns
    -------
    numpy.ndarray
        Shape (len(nulambda_lon_rad), len(ei_centers_keV)), in cm^2.
    """

    npix = len(nulambda_lon_rad)
    nEi = len(ei_centers_keV)

    ipix_grid, iei_grid = np.meshgrid(np.arange(npix), np.arange(nEi), indexing='ij')
    ipix_flat = ipix_grid.ravel()
    iei_flat = iei_grid.ravel()

    tot_aeff = np.empty(npix * nEi, dtype=float)
    for start in range(0, len(ipix_flat), grid_batch_size):
        end = min(start + grid_batch_size, len(ipix_flat))
        sl = slice(start, end)
        context = torch.stack([
            torch.as_tensor(nulambda_lon_rad[ipix_flat[sl]], dtype=torch.float32),
            torch.as_tensor(nulambda_colat_rad[ipix_flat[sl]], dtype=torch.float32),
            torch.as_tensor(ei_centers_keV[iei_flat[sl]], dtype=torch.float32),
        ], dim=1)
        tot_aeff[sl] = np.asarray(nf_response.evaluate_effective_area(context))

    return tot_aeff.reshape(npix, nEi)


def build_relative_hist_irf(nf_response: NFResponse,
                            axes: Axes,
                            output_path: Union[str, Path],
                            devices: Optional[List] = ("cpu",),
                            grid_batch_size: int = 200_000,
                            dtype=np.float32,
                            overwrite: bool = False,
                            show_progress: bool = True,
                            calibration_samples: int = 0) -> Path:
    """
    Build an IRFRelativeHistUnpolarized-compatible HDF5 file from an
    unpolarized NFResponse using a boundary-corrected midpoint fill and
    optional measured-axis calibration. See module docstring.

    Parameters
    ----------
    nf_response : NFResponse
        Must be unpolarized (nf_response.is_polarized == False).
    axes : histpy.Axes
        Target 6D grid, labels ['NuLambda', 'Ei', 'Epsilon', 'Phi', 'Theta',
        'Zeta']. See axes_from_h5_template() to reuse an existing file's
        binning, or build one by hand (NuLambda must be a HealpixAxis in the
        spacecraft frame, Zeta a PolarizationAxis whose convention is also
        defined in the spacecraft frame).
    output_path : str or Path
        Where to write the resulting HDF5 file (loadable with
        IRFRelativeHistUnpolarized.from_h5(output_path)).
    devices : list, optional
        Passed to NFResponse.init_compute_pool(). Defaults to a single CPU
        worker; pass e.g. ["cuda:0"] or [0, 1] to use GPU(s) instead.
    grid_batch_size : int, optional
        Upper bound on the number of (NuLambda, Ei, Epsilon, Phi, Theta,
        Zeta) bin combinations evaluated by the NF response in one call.
        This only bounds memory use -- the total number of evaluations is
        set by `axes` (see module docstring). It is unrelated to
        nf_response's own area_batch_size/density_batch_size, which control
        how each such call is internally split across compute-pool workers.
    dtype : numpy dtype, optional
        dtype of the output histogram contents.
    overwrite : bool, optional
        Passed to Histogram.write().
    show_progress : bool, optional
        Print a progress bar over incident directions.
    calibration_samples : int, optional
        Number of joint NN draws per incident direction and energy. Zero
        (default) keeps the boundary-corrected midpoint fill. A positive
        number calibrates the four measured marginals using the one-expected-draw
        threshold above and retains the sampled fraction within the grid.

    Returns
    -------
    Path
        `output_path`, for convenience.
    """

    if nf_response.is_polarized:
        raise ValueError("nf_response is polarized; build_relative_hist_irf() only supports "
                          "unpolarized NF responses (see UnpolarizedNFFarFieldInstrumentResponseFunction).")

    _validate_axes(axes)

    nulambda_axis, ei_axis, epsilon_axis, phi_axis, theta_axis, zeta_axis = (
        axes[label] for label in _EXPECTED_LABELS)

    if calibration_samples < 0 or grid_batch_size <= 0:
        raise ValueError("calibration_samples must be nonnegative and grid_batch_size positive")

    directions = nulambda_axis.pix2skycoord(np.arange(nulambda_axis.nbins))
    lon = directions.lon.rad
    colat = np.pi / 2 - directions.lat.rad
    energies = _to_value(ei_axis.centers, u.keV)
    edges = [_to_value(epsilon_axis.edges), _to_value(phi_axis.edges, u.rad),
             _to_value(theta_axis.edges, u.rad), _to_value(zeta_axis.edges, u.rad)]
    energy_limits, phi_limits = nf_response.measured_bounds
    bins, phi, geo, az, weights = _angular_nodes(*edges[1:], phi_limits)
    contents = np.zeros(axes.nbins, dtype=dtype)
    pixels = range(nulambda_axis.nbins)
    if show_progress:
        from tqdm.auto import tqdm
        pixels = tqdm(pixels, desc="Filling relative hist IRF", unit="pixel")

    nf_response.init_compute_pool(list(devices))
    try:
        area = _evaluate_effective_area_grid(nf_response, lon, colat, energies, grid_batch_size)
        for p in pixels:
            relative = RelativeCDSCoordinates(directions[p].cartesian.xyz.value, zeta_axis.convention)
            x, y, z = relative.to_cds(geo, az)
            angular = (bins, phi, np.arctan2(y, x) % (2 * np.pi), np.arctan2(np.hypot(x, y), z), weights)
            for j, energy in enumerate(energies):
                if (area[p, j] == 0 or len(bins) == 0 or
                        energy * (1 + edges[0][-1]) <= energy_limits[0] or
                        energy * (1 + edges[0][0]) >= energy_limits[1]):
                    continue
                photon = torch.tensor([lon[p], colat[p], energy], dtype=torch.float32)
                table = _midpoint_slice(nf_response, photon, edges[0], energy_limits, angular,
                                        contents.shape[3:], grid_batch_size)
                if calibration_samples:
                    counts = _sample_marginals(nf_response, photon, relative, edges,
                                               calibration_samples, grid_batch_size)
                    if table.sum() == 0:
                        raise ValueError(f"Zero midpoint support at pixel {p}, Ei={energy} keV")
                    try:
                        _calibrate_slice(table, counts, calibration_samples)
                    except (ValueError, RuntimeError) as exc:
                        raise ValueError(f"Calibration at pixel {p}, Ei={energy} keV: {exc}") from exc
                contents[p, j] = area[p, j] * table
    finally:
        nf_response.shutdown_compute_pool()

    hist = Histogram(axes, contents=contents, unit=u.cm * u.cm, copy_contents=False)

    output_path = Path(output_path)
    hist.write(str(output_path), name="IRF", overwrite=overwrite)

    return output_path


def build_relative_hist_aeff(nf_response: NFResponse,
                             nulambda_axis: HealpixAxis,
                             ei_axis: Axis,
                             output_path: Union[str, Path],
                             devices: Optional[List] = ("cpu",),
                             grid_batch_size: int = 200_000,
                             overwrite: bool = False,
                             group: str = "AEFF") -> Path:
    """
    Build a standalone total-effective-area histogram (axes ['NuLambda',
    'Ei'], contents in cm^2) from an
    UnpolarizedNFFarFieldInstrumentResponseFunction, suitable for the `aeff`
    argument of IRFRelativeHistUnpolarized.

    Since this only calls NFResponse.evaluate_effective_area() (no density
    model evaluations), it is much cheaper than build_relative_hist_irf(),
    and `nulambda_axis`/`ei_axis` can therefore use a finer grid than
    whatever is used for the full differential response -- they don't need
    to match its NuLambda/Ei binning at all.

    Parameters
    ----------
    nf_response : NFResponse
        Must be unpolarized (nf_response.is_polarized == False).
    nulambda_axis : histpy.HealpixAxis
        Target photon-direction grid, in the spacecraft frame.
    ei_axis : histpy.Axis
        Target true-energy grid, with units of energy.
    output_path : str or Path
        Where to write the resulting HDF5 file. If this is the same file
        a build_relative_hist_irf() call also writes its "IRF" group to
        (HDF5 groups coexist fine in one file, and Histogram.write() only
        ever touches the group it is writing, per its own `name`/`group`),
        IRFRelativeHistUnpolarized.from_h5() picks this histogram up
        automatically -- no need to pass `aeff` explicitly. Otherwise,
        load it back with histpy.Histogram.open(output_path, group) and
        pass the result as IRFRelativeHistUnpolarized(..., aeff=<that
        histogram>).
    devices, grid_batch_size, overwrite : see build_relative_hist_irf().
    group : str, optional
        HDF5 group name the histogram is written under. Defaults to
        "AEFF", the group name IRFRelativeHistUnpolarized.from_h5() looks
        for automatically.

    Returns
    -------
    Path
        `output_path`, for convenience.
    """

    if nf_response.is_polarized:
        raise ValueError("nf_response is polarized; build_relative_hist_aeff() only supports "
                          "unpolarized NF responses (see UnpolarizedNFFarFieldInstrumentResponseFunction).")

    if not isinstance(nulambda_axis, HealpixAxis):
        raise ValueError("nulambda_axis must be a HealpixAxis")

    if not isinstance(nulambda_axis.coordsys, SpacecraftFrame):
        raise ValueError("nulambda_axis must be defined in the spacecraft frame")

    if ei_axis.unit is None or not ei_axis.unit.is_equivalent(u.keV):
        raise ValueError("ei_axis is expected to have units of energy.")

    npix = nulambda_axis.nbins

    nulambda_dir = nulambda_axis.pix2skycoord(np.arange(npix))
    nulambda_lon_rad = nulambda_dir.lon.rad
    nulambda_colat_rad = np.pi / 2 - np.clip(nulambda_dir.lat.rad, -np.pi / 2, np.pi / 2)

    ei_centers_keV = _to_value(ei_axis.centers, u.keV)

    nf_response.init_compute_pool(list(devices))
    try:
        tot_aeff = _evaluate_effective_area_grid(
            nf_response, nulambda_lon_rad, nulambda_colat_rad, ei_centers_keV, grid_batch_size)
    finally:
        nf_response.shutdown_compute_pool()

    hist = Histogram(Axes([nulambda_axis, ei_axis]), contents=tot_aeff, unit=u.cm * u.cm)

    output_path = Path(output_path)
    hist.write(str(output_path), name=group, overwrite=overwrite)

    return output_path


def main():
    from cosipy.util import fetch_wasabi_file

    parser = argparse.ArgumentParser(description="Build a relative histogram IRF from an unpolarized NN.")
    parser.add_argument("--model", type=Path, help="Local NF checkpoint (default: fetch the DC4 model)")
    parser.add_argument("--template", type=Path, help="Local histogram with IRF axes (default: fetch the example)")
    parser.add_argument("--output", type=Path, default=Path("relative_hist_irf_from_nf_response.h5"))
    parser.add_argument("--ei-edges", nargs="+", type=float, help="Incident energy edges in keV (log axis)")
    parser.add_argument("--epsilon-edges", nargs="+", type=float, help="Fractional measured-energy error edges")
    parser.add_argument("--calibrate", action="store_true", help="Match the four measured-axis projections")
    parser.add_argument("--calibration-samples", type=int, default=8192,
                        help="Joint NN draws per photon energy and direction with --calibrate (default: 8192)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                        help="Use CPU or all visible CUDA devices")
    parser.add_argument("--aeff-only", action="store_true", help="Write only the finer total-effective-area grid")
    args = parser.parse_args()
    if any(path is not None and path.resolve() == args.output.resolve()
           for path in (args.model, args.template)):
        parser.error("Choose an output path distinct from the input files")
    if args.calibrate and (args.calibration_samples <= 0 or args.aeff_only):
        parser.error("--calibrate requires a positive sample count and a full IRF build")
    devices = ["cpu"] if args.device == "cpu" else [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if not devices:
        parser.error("--device cuda requires at least one visible GPU")
    if args.model is None:
        args.model = Path("unpolarized_nfresponse_v1-01.pt")
        fetch_wasabi_file("COSI-SMEX/DC4/Data/Responses/unpolarized_nfresponse_v1-01.pt",
                          output=str(args.model), checksum="bf2d0c16eac5954fb56489480c2602ca")

    response = NFResponse(path_to_model=args.model, devices=devices, area_compile_mode=None,
                          density_compile_mode=None, density_batch_size=8192, show_progress=False)
    if not args.aeff_only:
        if args.template is None:
            args.template = Path("ResponseContinuum.area.relative.nonsparse.h5")
            fetch_wasabi_file("COSI-SMEX/develop/Data/Responses/ResponseContinuum.area.relative.nonsparse.h5.zip",
                              output=str(args.template) + ".zip", unzip=True,
                              checksum="7c082917a3bcb22d6f7116b0a6831007")
        axes = axes_from_h5_template(args.template)
        replacement = {}
        if args.ei_edges is not None:
            replacement["Ei"] = Axis(np.array(args.ei_edges) * u.keV, label="Ei", scale="log")
        if args.epsilon_edges is not None:
            replacement["Epsilon"] = Axis(args.epsilon_edges, label="Epsilon")
        axes = Axes([replacement.get(label, axes[label]) for label in _EXPECTED_LABELS])
        build_relative_hist_irf(response, axes, args.output, devices=devices, overwrite=True,
                                calibration_samples=args.calibration_samples if args.calibrate else 0)

    area_sky = HealpixAxis(nside=32, scheme="ring", coordsys=SpacecraftFrame(), label="NuLambda")
    area_energy = Axis(np.geomspace(50, 10000, 41) * u.keV, label="Ei", scale="log")
    build_relative_hist_aeff(response, area_sky, area_energy, args.output, devices=devices, overwrite=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
