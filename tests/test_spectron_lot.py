"""process_lot_spectron gives what process_plane_spectron gives, plane by plane, for a whole lot at once.

procres loads a lot of intervals as one (polarization, frequency, time, m, l) array; process_lot_spectron runs all its
(interval, Stokes) planes in parallel on the C++ side. Each plane must come out exactly as a process_plane_spectron
call on the same plane, the cube must be changed in place the same way, and the shared accumulators must hold the same
sums (to rounding: the planes add into them in another order) once the run's finish has copied them back.
"""
import numpy as np
import pytest

from test_spectron_layout import (NFREQ, NX, NY, SLICES, assert_same, make_config, make_inputs, make_run,
                                  reversed_bands, transposed_memory)

breifast_helpers = pytest.importorskip("breifast_helpers")

N_STOKES, N_TIMES, N_SLOTS = 2, 4, 2


def make_lot():
    """A (stokes, nfreq, time, ny, nx) cube, one group of shared images per Stokes slot, and per-plane inputs."""
    cube = np.empty((N_STOKES, NFREQ, N_TIMES, NY, NX), np.float32)
    for s in range(N_STOKES):
        for t in range(N_TIMES):
            cube[s, :, t] = make_inputs(seed=10 * s + t + 1)[0][0]       # its own noise and sources in every plane
    groups = []
    for s in range(N_STOKES):
        images = make_inputs(seed=100 + s)[1]                            # other noise terms per Stokes slot
        groups.append(images)
    planes = []
    for t in range(N_TIMES):
        for s in range(N_STOKES):
            gate = np.ones(NFREQ, bool)
            if (s, t) == (1, 2):
                gate[1] = False                                          # a plane with a band gated out
            planes.append(dict(time_index=t, stokes_index=s, u_index=None, nonzero_gate=gate,
                               weights=np.array([1.0, 0.5 + 0.1 * t], np.float32),
                               bmaj=np.full(NFREQ, 1.2 + 0.05 * t, np.float32),
                               bmin=np.full(NFREQ, 1.0, np.float32), bpa=np.full(NFREQ, 0.1 * s, np.float32),
                               group=s))
    return cube, groups, planes


def make_accumulators():
    """procres' accumulators: per-Stokes sums and counts, and maxima shared by every slot."""
    shared_max = dict(spvar_max=np.zeros((N_SLOTS, NY, NX)), spkurt_max=np.zeros((N_SLOTS, NY, NX)))
    per_stokes = []
    for _ in range(N_STOKES):
        d = {name: np.zeros((NY, NX)) for name in ("spvar_sum", "spskew_sum", "spkurt_sum", "spinvvar_sum",
                                                   "spmodel_sum")}
        d["spvar_counts"] = np.zeros((NY, NX), np.int64)
        d["pb_var_sum"] = np.zeros((NFREQ, NY, NX))
        d["pb_var_counts"] = np.zeros(NFREQ, np.int64)
        per_stokes.append(d)
    pb_ivar = [np.zeros((NFREQ, NY, NX)) for _ in range(N_STOKES)]
    return per_stokes, pb_ivar, shared_max


def run_plane_by_plane(cfg, cube, groups, planes, accumulators, pb_ivar, maxima):
    run = make_run(cfg, groups, pb_ivar, accumulators, maxima)
    results = []
    for p in planes:
        results.append(breifast_helpers.process_plane_spectron(
            run, cube[:, :, p["time_index"]], p["group"], p["stokes_index"], None, p["nonzero_gate"], p["weights"],
            p["bmaj"], p["bmin"], p["bpa"], [5.0] * len(SLICES)))
    run.finish()
    return results


def run_lot(cfg, cube, groups, planes, accumulators, pb_ivar, maxima):
    run = make_run(cfg, groups, pb_ivar, accumulators, maxima)
    results = breifast_helpers.process_lot_spectron(run, cube, planes, [[5.0] * len(SLICES)] * len(groups),
                                                    num_threads=4)
    run.finish()
    return results


@pytest.mark.parametrize("layout", ["contiguous", "transposed", "reversed_bands"])
def test_lot_matches_plane_by_plane(layout):
    cube, groups, planes = make_lot()

    ref_cube = cube.copy()
    ref_acc, ref_pb_ivar, ref_max = make_accumulators()
    ref = run_plane_by_plane(make_config("rms"), ref_cube, groups, planes, ref_acc, ref_pb_ivar, ref_max)
    assert sum(len(r["detections"]["x"]) for r in ref) > 0, "the test field must produce detections"
    assert all(ref_acc[s]["spvar_sum"].any() and ref_pb_ivar[s].any() for s in range(N_STOKES)), \
        "every slot's accumulators must receive something"

    lot_cube = {"contiguous": np.copy, "transposed": transposed_memory, "reversed_bands": reversed_bands}[layout](cube)
    lot_groups = groups
    if layout == "reversed_bands":
        assert lot_cube.strides[1] < 0
    if layout == "transposed":
        assert not lot_cube[0, 0, 0].flags.c_contiguous
        # the group images too, as procres' (l, m) stores read as (m, l), and a band axis of stride 0
        lot_groups = [{k: transposed_memory(v) for k, v in images.items()} for images in groups]
        for images in lot_groups:
            images["snr_cutoff"] = np.broadcast_to(images["snr_cutoff"][:1], images["snr_cutoff"].shape)
    lot_acc, lot_pb_ivar, lot_max = make_accumulators()
    res = run_lot(make_config("rms"), lot_cube, lot_groups, planes, lot_acc, lot_pb_ivar, lot_max)

    assert len(res) == len(planes)
    for i, (a, b) in enumerate(zip(ref, res)):
        assert "error" not in b, b.get("error")
        assert_same(a, b, f"plane {i}")
    np.testing.assert_array_equal(np.asarray(lot_cube), ref_cube)

    for s in range(N_STOKES):
        for name in ("spvar_sum", "spskew_sum", "spkurt_sum", "spinvvar_sum", "spmodel_sum", "pb_var_sum"):
            np.testing.assert_allclose(lot_acc[s][name], ref_acc[s][name], rtol=1e-12, atol=0, err_msg=name)
        for name in ("spvar_counts", "pb_var_counts"):
            np.testing.assert_array_equal(lot_acc[s][name], ref_acc[s][name], err_msg=name)
        np.testing.assert_allclose(lot_pb_ivar[s], ref_pb_ivar[s], rtol=1e-12, atol=0, err_msg="pb_ivar")
    for name in ("spvar_max", "spkurt_max"):
        np.testing.assert_array_equal(lot_max[name], ref_max[name], err_msg=name)


def test_accumulators_reach_the_caller_at_finish():
    """The planes add into the run's copies; the caller's arrays change only when finish copies them back."""
    cube, groups, planes = make_lot()
    acc, pb_ivar, maxima = make_accumulators()
    run = make_run(make_config("rms"), groups, pb_ivar, acc, maxima)
    breifast_helpers.process_lot_spectron(run, cube, planes, [[5.0] * len(SLICES)] * len(groups), num_threads=4)
    caller_arrays = [*pb_ivar, *maxima.values(), *(a for d in acc for a in d.values())]
    assert not any(a.any() for a in caller_arrays)
    run.finish()
    assert all(a.any() for a in caller_arrays)


def test_pb_var_counts_count_each_plane_once_on_a_small_plane():
    """A plane with fewer pixels than the run has lock chunks: each plane adds 1 to every usable band's count, once."""
    ny, nx, n_planes = 12, 12, 3
    cfg = make_config("rms")
    cfg.ny, cfg.nx = ny, nx
    cfg.boxsize, cfg.flood_cell_size, cfg.edge_margin = 5, 4, 1
    images = dict(
        accept_mask=np.ones((NFREQ, ny, nx), bool), mean_image=np.zeros((NFREQ, ny, nx), np.float32),
        snr_cutoff=np.zeros((NFREQ, ny, nx), np.float32), flux_cutoff=np.zeros((NFREQ, ny, nx), np.float32),
        selfnoise_offset=np.zeros((ny, nx), np.float32), dde_noise=np.zeros((ny, nx), np.float32),
        nm_noise=np.zeros((ny, nx), np.float32), noise_scale_sqrt=np.ones((ny, nx), np.float32),
        selfnoise=np.full((ny, nx), 1e-3, np.float32), baseline_flux=np.full((ny, nx), 1e-3, np.float32))
    acc = dict(spvar_sum=np.zeros((ny, nx)), spskew_sum=np.zeros((ny, nx)), spkurt_sum=np.zeros((ny, nx)),
               spinvvar_sum=np.zeros((ny, nx)), spmodel_sum=np.zeros((ny, nx)),
               spvar_counts=np.zeros((ny, nx), np.int64), pb_var_sum=np.zeros((NFREQ, ny, nx)),
               pb_var_counts=np.zeros(NFREQ, np.int64))
    maxima = dict(spvar_max=np.zeros((1, ny, nx)), spkurt_max=np.zeros((1, ny, nx)))
    run = make_run(cfg, [images], accumulators=[acc], maxima=maxima)
    rng = np.random.default_rng(3)
    for _ in range(n_planes):
        cube = rng.normal(0, 1e-3, (1, NFREQ, ny, nx)).astype(np.float32)
        result = breifast_helpers.process_plane_spectron(
            run, cube, 0, 0, None, np.ones(NFREQ, bool), np.ones(NFREQ, np.float32), np.full(NFREQ, 1.2, np.float32),
            np.full(NFREQ, 1.0, np.float32), np.zeros(NFREQ, np.float32), [5.0] * len(SLICES))
        assert "error" not in result, result.get("error")
    run.finish()
    np.testing.assert_array_equal(acc["pb_var_counts"], np.full(NFREQ, n_planes))
