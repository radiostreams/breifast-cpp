"""process_plane_spectron gives what breifast's Python process_plane gives, plane by plane.

The references are planes breifast's cpp_kernel.py saves in its dump mode (cpp_kernel=dump, BREIFAST_CPP_DUMP_DIR).
A directory's shared.npz holds the SpectronConfig fields (config.*), the band slices (band_slices.*), the SpectronRun's
other arguments (run.*) and the arrays of each Stokes' group without accumulators (group.<Stokes>.*); each
plane.<interval>.<Stokes>.npz holds process_plane_spectron's arguments but the run and the group (plane.*) and the
Python results (ref.*). The tolerances are those of cpp_kernel.py's verify mode.

The files are under tests/fixtures/spectron, or $BREIFAST_SPECTRON_REFERENCE_DIR, searched recursively.
"""
import glob
import os

import numpy as np
import pytest

import breifast_helpers

REFERENCE_DIR = os.environ.get("BREIFAST_SPECTRON_REFERENCE_DIR",
                               os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "spectron"))
PATHS = sorted(glob.glob(os.path.join(REFERENCE_DIR, "**", "plane.*.npz"), recursive=True))

DETECTION_COLUMNS = ("x", "y", "peak_flux", "sigma", "sigma_ext", "sigma_rms", "flooded", "sigma_lmad", "sigma_gmad",
                     "selfnoise", "enf", "beamchi2", "psf_iso", "psf_iso_x", "psf_corr", "dip_src", "dip_mirror",
                     "dip_sep", "boost", "size", "ln")

COUNTERS = ("flood_dropped_islands", "flood_dropped_cells", "edge_dropped", "rms_dropped", "flood_tagged")


def load_shared(directory):
    """The config, the SpectronRun's other arguments and the groups' arrays by Stokes of a dump directory."""
    with np.load(os.path.join(directory, "shared.npz")) as f:
        data = {key: f[key] for key in f.files}
    config = breifast_helpers.SpectronConfig()
    for key, value in data.items():
        if key.startswith("config."):
            setattr(config, key.removeprefix("config."), value.tolist())
    config.set_band_slices(list(zip(data["band_slices.start"].tolist(), data["band_slices.stop"].tolist(),
                                    data["band_slices.label"].tolist())))
    run = dict(baseline_flux=None)  # the argument a run without it saves none of
    groups = {}
    for key, value in data.items():
        part, _, name = key.partition(".")
        if part == "run":
            run[name] = value
        elif part == "group":
            label, _, name = name.partition(".")
            groups.setdefault(label, {})[name] = value
    return config, run, groups


def load_plane(path):
    """The Stokes, the process_plane_spectron arguments but the run and the group, and the Python results of a saved
    plane."""
    with np.load(path) as f:
        data = {key: f[key] for key in f.files}
    plane = dict(u_index=None, bmaj=None, bmin=None, bpa=None)  # the arguments a plane without them saves none of
    plane.update({key.removeprefix("plane."): value for key, value in data.items() if key.startswith("plane.")})
    plane["stokes_index"] = int(plane["stokes_index"])
    if plane["u_index"] is not None:
        plane["u_index"] = int(plane["u_index"])
    plane["slice_threshold"] = plane["slice_threshold"].tolist()
    ref = {key.removeprefix("ref."): value for key, value in data.items() if key.startswith("ref.")}
    _, _, label, _ = os.path.basename(path).split(".")
    return label, plane, ref


def load(path):
    """The config, the saved inputs by part (run, group, plane) and the Python results of a saved plane."""
    config, run, groups = load_shared(os.path.dirname(path))
    label, plane, ref = load_plane(path)
    return config, dict(run=run, group=groups[label], plane=plane), ref


def run_plane(config, inputs, use_gpu=False):
    """process_plane_spectron on a saved plane, in a run with its one group; its pb_ivar copied back after it."""
    run = breifast_helpers.SpectronRun(config, [inputs["group"]], use_gpu=use_gpu, **inputs["run"])
    result = breifast_helpers.process_plane_spectron(run, group=0, **inputs["plane"])
    run.finish()
    return result


def close(a, b, rtol, atol=0.0):
    """None when equal (NaNs equal) to the tolerance, else the worst difference."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    same = (a == b) | (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=rtol, atol=atol)
    if same.all():
        return None
    bad = np.flatnonzero(~same.ravel())
    k = bad[np.argmax(np.abs(a.ravel()[bad] - b.ravel()[bad]))]
    return f"{len(bad)}/{a.size} differ, worst at {k}: {a.ravel()[k]!r} vs {b.ravel()[k]!r}"


def differences(result, inputs, ref):
    diffs = {}

    def check(name, a, b, rtol, atol=0.0):
        d = close(a, b, rtol, atol)
        if d:
            diffs[name] = d

    check("usable", ref["usable"], result["usable"], 0)
    check("live_without_finite", ref["live_without_finite"], result["live_without_finite"], 0)
    check("counters", ref["counters"], [result[name] for name in COUNTERS], 0)
    check("cube after", ref["cube_after"], inputs["plane"]["cube"][inputs["plane"]["stokes_index"]], 1e-5)
    if "pb_ivar" in ref:
        check("pb_ivar", ref["pb_ivar"], inputs["group"]["pb_ivar"], 1e-5)

    if result["returned_early"]:
        if "minsig" in ref:
            diffs["returned_early"] = "C++ returned early, Python did not"
        return diffs
    if ("minsig" in ref) != (result["minsig"] is not None):
        diffs["minsig"] = f"{ref.get('minsig')} vs {result['minsig']}"
    elif "minsig" in ref:
        check("minsig", ref["minsig"], result["minsig"], 1e-6)
        check("maxsig", ref["maxsig"], result["maxsig"], 1e-6)
        check("mednoises", ref["mednoises"], result["mednoises"], 1e-6)
        for j in range(3):
            if (f"hist{j}" in ref) != (result["hist"][j] is not None):
                diffs[f"hist{j}"] = "present in one only"
            elif f"hist{j}" in ref:
                # the float32 SNR against Python's float64 one moves a few pixels across bin edges: a bin may differ
                # by 3e-7 of the histogram's total (21 counts in a GX339 plane's 69 M; none below 3.3 M)
                check(f"hist{j}", ref[f"hist{j}"], result["hist"][j], 0, 3e-7 * np.sum(ref[f"hist{j}"]))

    det = result["detections"]
    n_ref = len(ref.get("det.x", []))
    if n_ref != len(det["x"]):
        diffs["rows"] = f"{n_ref} vs {len(det['x'])}"
    elif n_ref:
        order_ref = np.lexsort((ref["det.x"], ref["det.y"], ref["det.band"].astype(str)))
        order = np.lexsort((det["x"], det["y"], np.asarray(det["band"]).astype(str)))
        if list(ref["det.band"].astype(str)[order_ref]) != list(np.asarray(det["band"]).astype(str)[order]):
            diffs["band"] = "labels differ"
        for col in DETECTION_COLUMNS:
            if f"det.{col}" in ref:
                check(col, np.asarray(ref[f"det.{col}"])[order_ref], np.asarray(det[col])[order], 1e-4)

    peaks = dict(result["nominal_peaks"])
    ref_peaks = {key.removeprefix("nominal_peaks."): value for key, value in ref.items()
                 if key.startswith("nominal_peaks.")}
    if set(peaks) != set(ref_peaks):
        diffs["nominal_peaks"] = f"bands {sorted(ref_peaks)} vs {sorted(peaks)}"
    for band in ref_peaks.keys() & peaks.keys():
        a = ref_peaks[band].reshape(-1, 3)
        b = np.asarray(peaks[band]).reshape(-1, 3)
        a = a[np.lexsort((a[:, 0], a[:, 2], a[:, 1]))]
        b = b[np.lexsort((b[:, 0], b[:, 2], b[:, 1]))]
        check(f"nominal_peaks[{band}]", a, b, 1e-6)

    variance = result["variance"]
    ref_variance = {key.removeprefix("variance."): value for key, value in ref.items() if key.startswith("variance.")}
    if bool(ref_variance) != (variance is not None):
        diffs["variance"] = f"present: {bool(ref_variance)} vs {variance is not None}"
    elif variance is not None:
        # spskew is a float32 sum of cubes with heavy cancellation: compared to an absolute tolerance as well
        for name, rtol, atol in (("spvar", 1e-5, 0), ("spskew", 1e-4, 1e-4), ("spkurt", 1e-4, 0), ("counts", 0, 0),
                                 ("inv_var", 1e-5, 0), ("model_excess", 1e-4, 0), ("pb_var", 1e-5, 0)):
            if name in ref_variance:
                check(f"variance.{name}", ref_variance[name], variance[name], rtol, atol)
    return diffs


@pytest.mark.skipif(not PATHS, reason=f"no reference planes under {REFERENCE_DIR}")
@pytest.mark.parametrize("path", PATHS, ids=lambda p: os.path.relpath(p, REFERENCE_DIR))
def test_plane_matches_python(path):
    config, inputs, ref = load(path)
    diffs = differences(run_plane(config, inputs), inputs, ref)
    assert not diffs, "; ".join(f"{name}: {d}" for name, d in diffs.items())


@pytest.mark.skipif(not PATHS, reason=f"no reference planes under {REFERENCE_DIR}")
def test_planes_after_other_planes():
    """Every plane again, in reverse order: each runs on the scratch the plane before left, from another case (other
    shapes, channels and options), and must still match."""
    failed = {}
    for path in reversed(PATHS):
        config, inputs, ref = load(path)
        diffs = differences(run_plane(config, inputs), inputs, ref)
        if diffs:
            failed[os.path.relpath(path, REFERENCE_DIR)] = diffs
    assert not failed, failed
