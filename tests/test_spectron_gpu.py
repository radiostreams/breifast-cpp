"""process_lot_spectron on a GPU run gives what it gives on a CPU run, to a tolerance.

The GPU sums in other orders and in other precisions in places (the donut std in float, the cutoff means), so the floats
are compared with a relative tolerance and a floor at a small fraction of each array's largest value (the sums of
cubes cancel). The detections, their positions and every count must be the same.
"""
import os

import numpy as np
import pytest

from test_spectron_layout import NFREQ, NX, NY, SLICES, make_config, make_inputs
from test_spectron_reference import PATHS, REFERENCE_DIR, load, run_plane

breifast_helpers = pytest.importorskip("breifast_helpers")
pytestmark = pytest.mark.skipif(not getattr(breifast_helpers, "has_gpu", False), reason="GPU build required")

N_TIMES, N_SLOTS = 3, 2
RTOL = 1e-4
ATOL_FRACTION = 1e-4   # of the largest |value| of each array

CASES = ["base", "polarized", "band_noise_models", "fixed_beam", "no_accumulators", "skip_detection", "no_mean",
         "broadcast_flux_cutoff", "broadcast_snr_cutoff"]


def make_case(case, estimator):
    """The config, cube, group dicts, maxima and planes of one case; slot 0 is a Stokes plane, slot 1 a U, slot 2 a
    Q."""
    cfg = make_config(estimator)
    if case == "fixed_beam":
        halfsize = 3
        yy, xx = np.mgrid[-halfsize:halfsize + 1, -halfsize:halfsize + 1]
        cfg.fixed_beam = True
        cfg.fixed_halfsize = halfsize
        cfg.fixed_kernel = np.exp(-(yy ** 2 + xx ** 2) / (2 * 1.3 ** 2)).astype(np.float32).ravel().tolist()
        cfg.fixed_bmaj = 1.3
    if case == "skip_detection":
        cfg.skip_detection = True
    if case == "no_mean":
        cfg.subtract_mean = False

    cube = np.empty((3, NFREQ, N_TIMES, NY, NX), np.float32)
    for s in range(3):
        for t in range(N_TIMES):
            cube[s, :, t] = make_inputs(seed=10 * s + t + 1)[0][0]
    rng = np.random.default_rng(7)
    groups = []
    for g in range(2):
        images = make_inputs(seed=100 + g)[1]
        d = {k: v for k, v in images.items() if k != "baseline_flux"}
        d["nm_noise_band"] = None
        if case == "band_noise_models":
            d["nm_noise_band"] = np.abs(rng.normal(0, 1e-7, (NFREQ, NY, NX))).astype(np.float32)
        # one cutoff map per band and the other shared by every band: the two maps have different band strides
        if case == "broadcast_flux_cutoff":
            d["snr_cutoff"] = np.stack([np.full((NY, NX), 0.5 + c, np.float32) for c in range(NFREQ)])
            d["flux_cutoff"] = np.broadcast_to(d["flux_cutoff"][:1], d["flux_cutoff"].shape)
        if case == "broadcast_snr_cutoff":
            d["snr_cutoff"] = np.broadcast_to(np.full((1, NY, NX), 1.0, np.float32), (NFREQ, NY, NX))
            d["flux_cutoff"] = np.stack([np.full((NY, NX), 1e-6 * (1 + c), np.float32) for c in range(NFREQ)])
        d["pb_ivar"] = np.zeros((NFREQ, NY, NX))
        if case != "no_accumulators":
            d["accumulators"] = {name: np.zeros((NY, NX)) for name in ("spvar_sum", "spskew_sum", "spkurt_sum",
                                                                       "spinvvar_sum", "spmodel_sum")}
            d["accumulators"].update(spvar_counts=np.zeros((NY, NX), np.int64), pb_var_sum=np.zeros((NFREQ, NY, NX)),
                                     pb_var_counts=np.zeros(NFREQ, np.int64))
        else:
            d["accumulators"] = None
        groups.append(d)

    planes = []
    for t in range(N_TIMES):
        gate = np.ones(NFREQ, bool)
        if t == 1:
            gate[1] = False                                              # a plane with a band gated out
        common = dict(time_index=t, nonzero_gate=gate, weights=np.array([1.0, 0.5 + 0.1 * t], np.float32),
                      bmaj=np.full(NFREQ, 1.2 + 0.05 * t, np.float32), bmin=np.full(NFREQ, 1.0, np.float32),
                      bpa=np.full(NFREQ, 0.1, np.float32))
        planes.append(dict(common, stokes_index=0, u_index=None, group=0))
        if case == "polarized":
            planes.append(dict(common, stokes_index=2, u_index=1, group=1))   # P from slot 2 (Q) and slot 1 (U)
    maxima = None
    if case != "no_accumulators":
        maxima = dict(spvar_max=np.zeros((N_SLOTS, NY, NX)), spkurt_max=np.zeros((N_SLOTS, NY, NX)))
    return cfg, cube, groups, maxima, planes


def run(case, estimator, use_gpu, cube_values=()):
    """`cube_values` are (channel, time, y, x, value) written into slot 0 of the cube."""
    cfg, cube, groups, maxima, planes = make_case(case, estimator)
    for c, t, y, x, value in cube_values:
        cube[0, c, t, y, x] = value
    baseline_flux = make_inputs(seed=100)[1]["baseline_flux"]
    spectron_run = breifast_helpers.SpectronRun(cfg, groups, np.ones(NFREQ, np.float32), baseline_flux,
                                                use_gpu=use_gpu, **(maxima or {}))
    results = breifast_helpers.process_lot_spectron(spectron_run, cube, planes, [[5.0] * len(SLICES)] * len(groups),
                                                    num_threads=4)
    spectron_run.finish()
    return cube, groups, maxima, results


def assert_close(cpu, gpu, what):
    if isinstance(cpu, dict):
        assert set(cpu) == set(gpu), what
        for k in cpu:
            assert_close(cpu[k], gpu[k], f"{what}.{k}")
    elif isinstance(cpu, (list, tuple)):
        assert len(cpu) == len(gpu), what
        for i, (x, y) in enumerate(zip(cpu, gpu)):
            assert_close(x, y, f"{what}[{i}]")
    else:
        x = np.asarray(cpu)
        y = np.asarray(gpu)
        assert x.shape == y.shape, what
        if x.dtype.kind in "fc":
            finite = x[np.isfinite(x)]
            atol = ATOL_FRACTION * float(np.max(np.abs(finite))) if finite.size else 0.0
            np.testing.assert_allclose(y, x, rtol=RTOL, atol=atol, equal_nan=True, err_msg=what)
        else:
            np.testing.assert_array_equal(y, x, err_msg=what)


@pytest.mark.parametrize("estimator", ["rms", "mad"])
@pytest.mark.parametrize("case", CASES)
def test_gpu_lot_matches_cpu(case, estimator):
    cpu_cube, cpu_groups, cpu_maxima, cpu = run(case, estimator, use_gpu=False)
    gpu_cube, gpu_groups, gpu_maxima, gpu = run(case, estimator, use_gpu=True)
    if case != "skip_detection":
        assert sum(len(r["detections"]["x"]) for r in cpu) > 0, "the case must produce detections"

    for i, (a, b) in enumerate(zip(cpu, gpu)):
        assert "error" not in a, a.get("error")
        assert "error" not in b, b.get("error")
        assert_close(a, b, f"plane {i}")
    assert_close(cpu_cube, gpu_cube, "cube")
    for g, (a, b) in enumerate(zip(cpu_groups, gpu_groups)):
        assert_close(a["pb_ivar"], b["pb_ivar"], f"group {g} pb_ivar")
        if a["accumulators"] is not None:
            assert_close(a["accumulators"], b["accumulators"], f"group {g} accumulators")
    if cpu_maxima is not None:
        assert_close(cpu_maxima, gpu_maxima, "maxima")


def test_gpu_lot_with_infinite_pixels_matches_cpu():
    """An infinite pixel of the cube under a finite noise gives an infinite SNR, which the CPU leaves out of the
    detections and the sigma range. The MAD noise is a median, so one infinite pixel leaves the noise around it finite;
    the pixels are more than a boxsize from the sources, with +inf in channel 0 and -inf in channel 1."""
    infinite_pixels = [(0, 0, 80, 65, np.inf), (1, 2, 12, 10, -np.inf)]
    cpu_cube, cpu_groups, _, cpu = run("base", "mad", use_gpu=False, cube_values=infinite_pixels)
    gpu_cube, gpu_groups, _, gpu = run("base", "mad", use_gpu=True, cube_values=infinite_pixels)

    for i, (a, b) in enumerate(zip(cpu, gpu)):
        assert "error" not in a, a.get("error")
        assert "error" not in b, b.get("error")
        assert a["maxsig"] is None or np.isfinite(a["maxsig"]), f"plane {i}"
        assert a["minsig"] is None or np.isfinite(a["minsig"]), f"plane {i}"
        assert_close(a, b, f"plane {i}")
    assert_close(cpu_cube, gpu_cube, "cube")
    for g, (a, b) in enumerate(zip(cpu_groups, gpu_groups)):
        assert_close(a["pb_ivar"], b["pb_ivar"], f"group {g} pb_ivar")
        assert_close(a["accumulators"], b["accumulators"], f"group {g} accumulators")


@pytest.mark.skipif(not PATHS, reason=f"no reference planes under {REFERENCE_DIR}")
@pytest.mark.parametrize("path", PATHS, ids=lambda p: os.path.relpath(p, REFERENCE_DIR))
def test_gpu_reference_plane_matches_cpu(path):
    """The reference planes (test_spectron_reference.py) on the GPU give what they give on the CPU."""
    config, cpu_inputs, _ = load(path)
    _, gpu_inputs, _ = load(path)
    cpu = run_plane(config, cpu_inputs)
    gpu = run_plane(config, gpu_inputs, use_gpu=True)
    assert_close(cpu, gpu, "plane")
    assert_close(cpu_inputs["plane"]["cube"], gpu_inputs["plane"]["cube"], "cube")
    if "pb_ivar" in cpu_inputs["group"]:
        assert_close(cpu_inputs["group"]["pb_ivar"], gpu_inputs["group"]["pb_ivar"], "pb_ivar")
