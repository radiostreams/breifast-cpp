"""process_lot_spectron gives what process_plane_spectron gives, plane by plane, for a whole lot at once.

procres loads a lot of intervals as one (polarization, frequency, time, m, l) array; process_lot_spectron runs all its
(interval, Stokes) planes in parallel on the C++ side. Each plane must come out exactly as a process_plane_spectron
call on the same plane, the cube must be changed in place the same way, and the shared accumulators must hold the same
sums (to rounding: the planes fold into them in another order).
"""
import numpy as np
import pytest

from test_spectron_layout import NFREQ, NX, NY, SLICES, assert_same, make_config, make_inputs, transposed_memory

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
        d.update(shared_max)                                             # the same arrays in every slot's dict
        per_stokes.append(d)
    pb_ivar = [np.zeros((NFREQ, NY, NX)) for _ in range(N_STOKES)]
    return per_stokes, pb_ivar, shared_max


def run_plane_by_plane(cfg, cube, groups, planes, accumulators, pb_ivar):
    results = []
    for p in planes:
        images = groups[p["group"]]
        results.append(breifast_helpers.process_plane_spectron(
            cfg, cube[:, :, p["time_index"]], p["stokes_index"], None, p["nonzero_gate"], p["weights"],
            np.ones(NFREQ, np.float32), images["accept_mask"], images["mean_image"], images["snr_cutoff"],
            images["flux_cutoff"], images["selfnoise_offset"], images["dde_noise"], images["nm_noise"], None,
            images["noise_scale_sqrt"], images["selfnoise"], groups[0]["baseline_flux"], p["bmaj"], p["bmin"],
            p["bpa"], [5.0] * len(SLICES), pb_ivar[p["group"]], accumulators[p["group"]]))
    return results


def run_lot(cfg, cube, groups, planes, accumulators, pb_ivar):
    group_dicts = []
    for s, images in enumerate(groups):
        d = {k: v for k, v in images.items() if k != "baseline_flux"}
        d.update(nm_noise_band=None, slice_threshold=[5.0] * len(SLICES), pb_ivar=pb_ivar[s],
                 accumulators=accumulators[s])
        group_dicts.append(d)
    return breifast_helpers.process_lot_spectron(cfg, cube, planes, group_dicts, np.ones(NFREQ, np.float32),
                                                 groups[0]["baseline_flux"], num_threads=4)


@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
def test_lot_matches_plane_by_plane(layout):
    cube, groups, planes = make_lot()

    ref_cube = cube.copy()
    ref_acc, ref_pb_ivar, ref_max = make_accumulators()
    ref = run_plane_by_plane(make_config("rms"), ref_cube, groups, planes, ref_acc, ref_pb_ivar)
    assert sum(len(r["detections"]["x"]) for r in ref) > 0, "the test field must produce detections"
    assert all(ref_acc[s]["spvar_sum"].any() and ref_pb_ivar[s].any() for s in range(N_STOKES)), \
        "every slot's accumulators must receive something"

    lot_cube = cube.copy() if layout == "contiguous" else transposed_memory(cube)
    if layout == "transposed":
        assert not lot_cube[0, 0, 0].flags.c_contiguous
    lot_acc, lot_pb_ivar, lot_max = make_accumulators()
    res = run_lot(make_config("rms"), lot_cube, groups, planes, lot_acc, lot_pb_ivar)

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
