"""Make the reference planes of tests/test_spectron_reference.py with breifast's Python process_plane.

Each case builds a small synthetic cube with breifast's test helpers and runs process_residual_cube on it in
cpp_kernel dump mode: the SpectronRun's arguments go to <out>/<case>/shared.npz, and every searched plane's
process_plane_spectron arguments and Python results to <out>/<case>/plane.<interval>.<Stokes>.npz.

Run it in breifast's environment (breifast installed with its test group, on the spectron-reference-dump branch):

    python scripts/make_spectron_references.py --breifast ~/src/breifast --out tests/fixtures/spectron [case ...]
"""
import argparse
import glob
import os
import sys
import tempfile

import numpy as np


def cases(t):
    """The cases by name: the cube helper's arguments (cube), process_residual_cube's (run), and extra variables or
    a continuum catalog to add (extra)."""
    cdelt = t.CDELT_DEG
    return {
        # four channels, the mean subtracted, every histogram
        "f4_mean": dict(
            cube=dict(n_freq=4, sources=[(4, 55, 30, 80), (4, 20, 60, [10, 20, 30, 40]), (5, 40, 40, -30)]),
            run=dict(subtract_mean=True, histogram_detail=2, intervals=[4, 5])),
        # the rejection filters: mean flux, mean noise, snr and local noise; the faint islands pass them
        "f2_reject": dict(
            cube=dict(n_freq=2, sources=[(4, 55, 30, 80), (4, 30, 15, 15), (4, 65, 65, 20)]
                      + [(i, 20, 60, 40) for i in range(10)]),
            run=dict(reject_mean_threshold=0.2, reject_mean_noise_threshold=3, reject_mean_noise_boxsize=21,
                     reject_snr_threshold=2, reject_noise_threshold=3, intervals=[4])),
        # the global MAD, uneven channel weights, a channel without weight
        "f3_gmad": dict(
            cube=dict(n_freq=3, sources=[(4, 55, 30, 80), (6, 30, 20, [0, 30, 60])],
                      weights=_weights(3, {(1, 4): 0.0}, [1.0, 3.0, 10.0])),
            run=dict(noise_estimator="gmad", intervals=[4, 6])),
        # Stokes P from Q and U
        "iquv_p": dict(
            cube=dict(n_freq=2, stokes=("I", "Q", "U", "V"),
                      sources=[(4, 55, 30, 80, 0), (4, 30, 50, 40, 1), (4, 30, 50, -40, 2), (4, 60, 60, 50, 3)]),
            run=dict(detect_stokes_p=True, intervals=[4])),
        # a beam per plane, wider in the upper channels
        "f4_beam_plane": dict(
            cube=dict(n_freq=4, psf_maj_deg=[k * cdelt for k in (3.0, 3.5, 4.0, 4.5)], psf_min_deg=3 * cdelt),
            run=dict(beam_size=True, intervals=[4])),
        # a fixed elliptical, rotated beam
        "f2_beam_fixed": dict(
            cube=dict(n_freq=2),
            run=dict(beam_size=(12.0, 6.0, 30.0), intervals=[4])),
        # selfnoise and dde noise images
        "f4_selfnoise": dict(
            cube=dict(n_freq=4, selfnoise=t.SELFNOISE_LEVEL, dde_noise=t.DDE_NOISE_LEVEL,
                      sources=[(4, 55, 30, 80), (4, 20, 60, 20)]),
            run=dict(intervals=[4])),
        # a noise model image, per band, and a noise scale field
        "f3_noise_model": dict(
            cube=dict(n_freq=3, sources=[(4, 55, 30, 80), (4, 20, 60, 20)]),
            run=dict(noise_model_image="nm", noise_scale_image="nscale", selfnoise_scaling_factor=0,
                     ddenoise_scaling_factor=0, intervals=[4]),
            extra=_noise_model),
        # flood cells: a cell with tagged islands, a cell dropped, an island at the edge, one under the rms floor
        "f2_flood": dict(
            cube=dict(n_freq=2, ny=128, nx=128, sources=_flood_sources()),
            run=dict(flood_cell_size=32, flood_cell_max=3, flood_cell_hard=8, flood_rescue_min=-1, edge_margin=8,
                     min_sigma_rms=7.5, intervals=[4])),
        # the dipole test against a continuum catalog
        "f2_dipole": dict(
            cube=dict(n_freq=2, sources=[(4, 55, 30, 80), (4, 55, 36, -40)]),
            run=dict(beam_size=True, dipole_radius=2.5, intervals=[4]),
            extra=_continuum_catalog([(33.0, 55.0, 0.05), (60.0, 20.0, 0.01)])),
        # the noise statistics only
        "f2_skip": dict(
            cube=dict(n_freq=2),
            run=dict(skip_detection=True, intervals=[4])),
        # one channel: no variance
        "f1_single": dict(
            cube=dict(sources=[(4, 55, 30, 80), (4, 20, 60, -30)]),
            run=dict(histogram_detail=2, intervals=[4])),
        # islands touching the four edges and a corner, with a fixed beam: zero-padded stamps
        "f1_edges": dict(
            cube=dict(sources=[(4, 0, 40, 80), (4, 79, 20, 80), (4, 30, 0, 80), (4, 60, 79, 80), (4, 0, 0, 80)]),
            run=dict(beam_size=6.5, intervals=[4])),
        # a baseline flux image: the flux cutoff, and negative boosts from a negative baseline and a negative island
        "f2_baseline": dict(
            cube=dict(n_freq=2, sources=[(4, 55, 30, 80), (4, 20, 60, 60), (4, 40, 70, -60), (4, 65, 10, 15)]),
            run=dict(reject_flux_threshold=2, intervals=[4]),
            extra=_baseline_image),
        # a channel without data in the plane, and an avoid mask over one island
        "f3_gated": dict(
            cube=dict(n_freq=3, sources=[(4, 55, 30, 80), (4, 20, 60, 80)]),
            run=dict(intervals=[4]),
            extra=_gated_channel),
    }


def _weights(n_freq, changes, per_freq, nt=10):
    """(1, n_freq, nt) weights: per_freq in every interval, with {(freq, interval): weight} changes."""
    weights = np.broadcast_to(np.asarray(per_freq, np.float32).reshape(1, n_freq, 1), (1, n_freq, nt)).copy()
    for (freq, interval), weight in changes.items():
        weights[0, freq, interval] = weight
    return weights


def _flood_sources():
    """Five islands in one 32-pixel cell, ten in another, one by the edge, a faint one and a bright one apart."""
    tagged = [(4, 9 + 5 * k, 72, 40) for k in range(5)]
    dropped = [(4, 70 + 6 * (k % 4), 13 + 6 * (k // 4), 40) for k in range(10)]
    return tagged + dropped + [(4, 3, 100, 80), (4, 100, 100, 7), (4, 110, 60, 80)]


def _noise_model(t, path, workdir, n_freq):
    """Add the noise model (nm), its bands (nm_band) and the noise scale (nscale) to the cube."""
    import xarray

    ny, nx = t.NY, t.NX
    y, x = np.mgrid[:ny, :nx]
    ramp = (1 + x / nx + y / ny).astype(np.float32)
    nm = np.float32(0.5 * t.NOISE ** 2) * ramp
    bands = np.stack([nm * (1 + 0.5 * b) for b in range(n_freq)])
    scale = np.float32(0.5) + ramp / 2
    variables = xarray.Dataset(dict(nm=(("STOKES", "Y", "X"), nm[None]),
                                    nm_band=(("STOKES", "FREQ", "Y", "X"), bands[None]),
                                    nscale=(("STOKES", "Y", "X"), scale[None])))
    # appending writes the dataset's attributes over the store's: keep the cube's header
    variables.attrs = xarray.open_zarr(path).attrs
    variables.to_zarr(path, mode="a")
    return {}


def _baseline_image(t, path, workdir, n_freq):
    """A baseline flux image rising from 1 to 2 mJy left to right, negative around (20, 60)."""
    from astropy.io import fits

    y, x = np.mgrid[:t.NY, :t.NX]
    baseline = (1e-3 * (1 + x / t.NX)).astype(np.float32)
    baseline[15:26, 55:66] *= -1
    image = os.path.join(workdir, "baseline.fits")
    fits.PrimaryHDU(data=baseline).writeto(image)
    return dict(baseline_image=image)


def _gated_channel(t, path, workdir, n_freq):
    """Channel 1 of interval 4 without data (nonzero False), and an avoid mask around (20, 60)."""
    import zarr

    zarr.open_group(path, mode="r+")["nonzero"][:, 1, 4] = False
    return dict(avoid_mask=t._write_avoid_mask(os.path.join(workdir, "avoid.fits"), 20, 60))


def _continuum_catalog(sources):
    """A continuum catalog of (x, y, peak flux) sources, for source_catalog."""

    def extra(t, path, workdir, n_freq):
        from astropy.table import Table
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
        wcs.wcs.crval = list(t.CRVAL_DEG)
        wcs.wcs.crpix = [t.NX // 2, t.NY // 2]
        wcs.wcs.cdelt = [-t.CDELT_DEG, t.CDELT_DEG]
        x, y, flux = np.array(sources).T
        ra, dec = wcs.pixel_to_world_values(x, y)
        catalog = os.path.join(workdir, "continuum.ecsv")
        Table(dict(RA=ra, DEC=dec, Peak_flux=flux)).write(catalog, overwrite=True)
        return dict(source_catalog=catalog)

    return extra


def make_case(t, name, case, out):
    directory = os.path.join(out, name)
    os.makedirs(directory, exist_ok=True)
    for path in glob.glob(os.path.join(directory, "plane.*.npz")):
        os.remove(path)
    with tempfile.TemporaryDirectory() as workdir:
        cds = t._build_cube(os.path.join(workdir, "cube.zarr"), **case["cube"])
        run = dict(case["run"])
        if "extra" in case:
            run.update(case["extra"](t, cds, workdir, case["cube"].get("n_freq", 1)))
        kwargs = {**t.DETECT_KW, **t.NO_REJECT_KW, **run}
        os.environ["BREIFAST_CPP_DUMP_DIR"] = directory
        t._procres(cds, output_catalog=os.path.join(workdir, "candidates.ecsv"),
                   spvar_cds=os.path.join(workdir, "spvar.zarr"), ncpu=1, cpp_kernel="dump", **kwargs)
    summary(name, directory)


def summary(name, directory):
    """What the case's planes cover: rows, counters, variance, nominal peaks, size."""
    paths = sorted(glob.glob(os.path.join(directory, "plane.*.npz")))
    rows = 0
    counters = np.zeros(5, int)
    variance = 0
    peaks = 0
    for path in paths:
        with np.load(path) as f:
            rows += len(f["ref.det.x"]) if "ref.det.x" in f.files else 0
            counters += f["ref.counters"]
            variance += "ref.variance.spvar" in f.files
            peaks += sum(len(f[k]) for k in f.files if k.startswith("ref.nominal_peaks."))
    size = sum(os.path.getsize(p) for p in paths + [os.path.join(directory, "shared.npz")])
    print(f"{name:16s} planes {len(paths):2d}  rows {rows:3d}  counters {counters.tolist()}  "
          f"variance {variance}  nominal peaks {peaks:3d}  {size / 1e3:.0f} kB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--breifast", required=True, help="the breifast checkout, for its tests' cube helpers")
    parser.add_argument("--out", required=True, help="the directory the cases go to")
    parser.add_argument("case", nargs="*", help="the cases to make (all by default)")
    args = parser.parse_args()
    sys.path.insert(0, os.path.join(args.breifast, "tests"))
    import test_process_residual_cube as t

    all_cases = cases(t)
    for name in args.case or all_cases:
        make_case(t, name, all_cases[name], args.out)


if __name__ == "__main__":
    main()
