"""SpectronRun and process_plane_spectron refuse, with a ValueError naming the argument, the inputs the kernels
cannot take."""
import numpy as np
import pytest

from test_spectron_layout import NFREQ, SLICES, make_config, make_inputs, make_run, run_plane
from test_spectron_lot import make_accumulators, make_lot, run_lot

breifast_helpers = pytest.importorskip("breifast_helpers")


def run_with(cfg=None, group=0, stokes_index=0, u_index=None, nonzero_gate=np.ones(NFREQ, bool),
             weights=np.ones(NFREQ, np.float32), chanwidth=np.ones(NFREQ, np.float32), use_gpu=False,
             slice_threshold=None, bmaj=np.full(NFREQ, 1.2, np.float32), bmin=np.full(NFREQ, 1.0, np.float32),
             bpa=np.zeros(NFREQ, np.float32)):
    cube, images = make_inputs()
    cfg = cfg if cfg is not None else make_config("mad")
    return breifast_helpers.process_plane_spectron(
        make_run(cfg, [images], chanwidth=chanwidth, use_gpu=use_gpu), cube, group, stokes_index, u_index,
        nonzero_gate, weights, bmaj, bmin, bpa, slice_threshold if slice_threshold is not None else [5.0] * len(SLICES))


@pytest.mark.parametrize("slice_", [(-1, 1, "S"), (1, 1, "S"), (1, 0, "S"), (0, NFREQ + 1, "S")])
def test_band_slice_outside_the_channels(slice_):
    cfg = make_config("mad")
    cfg.set_band_slices(SLICES[:-1] + [slice_])
    with pytest.raises(ValueError, match="band slice S has the channel range"):
        run_with(cfg)


@pytest.mark.parametrize("max_sigma_bin", [0, -3, 1537])
def test_max_sigma_bin_outside_its_range(max_sigma_bin):
    cfg = make_config("mad")
    cfg.max_sigma_bin = max_sigma_bin
    with pytest.raises(ValueError, match="max_sigma_bin must be between 1 and 1536"):
        run_with(cfg)


@pytest.mark.parametrize("nfreq", [0, -1])
def test_nfreq_not_positive(nfreq):
    cfg = make_config("mad")
    cfg.nfreq = nfreq
    cfg.set_band_slices([])
    with pytest.raises(ValueError, match="nfreq must be positive"):
        run_with(cfg)


@pytest.mark.parametrize("name, value", [("bmaj", np.nan), ("bmaj", -1.0), ("bmin", 0.0), ("bpa", np.inf)])
def test_beam_axes_out_of_range(name, value):
    axes = dict(bmaj=np.full(NFREQ, 1.2, np.float32), bmin=np.full(NFREQ, 1.0, np.float32),
                bpa=np.zeros(NFREQ, np.float32))
    axes[name][1] = value
    with pytest.raises(ValueError, match="bmaj and bmin must be positive and finite"):
        run_with(**axes)


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan")])
def test_slice_threshold_not_positive(threshold):
    with pytest.raises(ValueError, match="every threshold must be positive"):
        run_with(slice_threshold=[5.0] * (len(SLICES) - 1) + [threshold])


@pytest.mark.parametrize("stokes_index, u_index", [(1, None), (-1, None), (0, 1), (0, -1)])
def test_stokes_slot_outside_the_cube(stokes_index, u_index):
    # make_inputs' cube has one Stokes slot
    with pytest.raises(ValueError, match="stokes_index or u_index outside the cube"):
        run_with(stokes_index=stokes_index, u_index=u_index)


def test_band_slice_label_used_twice():
    cfg = make_config("mad")
    cfg.set_band_slices(SLICES[:-1] + [(0, 1, "S"), (1, 2, "S")])
    with pytest.raises(ValueError, match="band slice label S is used twice"):
        run_with(cfg)


def test_group_outside_the_run():
    # run_with's run has one group
    with pytest.raises(ValueError, match="group: outside the run's groups"):
        run_with(group=1)


def test_unknown_group_key():
    _, images = make_inputs()
    images["snr_cutof"] = images.pop("snr_cutoff")
    with pytest.raises(ValueError, match="unknown key snr_cutof"):
        make_run(make_config("mad"), [images])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, None])
def test_accept_mask_must_be_bool(dtype):
    _, images = make_inputs()
    images["accept_mask"] = None if dtype is None else images["accept_mask"].astype(dtype)
    with pytest.raises(ValueError, match="accept_mask: expected a bool array"):
        make_run(make_config("mad"), [images])


def test_accumulators_need_the_maxima():
    _, groups, _ = make_lot()
    acc, pb_ivar, _ = make_accumulators()
    with pytest.raises(ValueError, match="need the run's spvar_max and spkurt_max"):
        make_run(make_config("mad"), groups, pb_ivar, acc)


def test_maxima_in_the_accumulators_are_refused():
    # the maxima are the run's: a group's accumulators that still hold them would be ignored
    _, groups, _ = make_lot()
    acc, pb_ivar, maxima = make_accumulators()
    acc[0]["spvar_max"] = maxima["spvar_max"]
    with pytest.raises(ValueError, match="unknown key spvar_max"):
        make_run(make_config("mad"), groups, pb_ivar, acc, maxima)


@pytest.mark.parametrize("name", ["pb_ivar", "spvar_sum", "spvar_counts", "pb_var_sum", "pb_var_counts",
                                  "spvar_max"])
def test_arrays_the_planes_add_into_must_be_numpy_arrays(name):
    # finish copies into them after the run is built: a list would become a numpy copy that is gone by then
    _, groups, _ = make_lot()
    acc, pb_ivar, maxima = make_accumulators()
    if name == "pb_ivar":
        pb_ivar[0] = pb_ivar[0].tolist()
    elif name == "spvar_max":
        maxima[name] = maxima[name].tolist()
    else:
        acc[0][name] = acc[0][name].tolist()
    with pytest.raises(ValueError, match=f"{name}: expected a numpy array"):
        make_run(make_config("mad"), groups, pb_ivar, acc, maxima)


@pytest.mark.parametrize("name", ["nonzero_gate", "weights", "chanwidth"])
def test_per_channel_input_is_required(name):
    with pytest.raises(ValueError, match=f"{name}: required, got None"):
        run_with(**{name: None})


@pytest.mark.parametrize("name", ["nonzero_gate", "weights"])
def test_per_channel_plane_input_is_required_in_a_lot(name):
    cube, groups, planes = make_lot()
    planes[3][name] = None
    with pytest.raises(ValueError, match=f"{name}: required, got None"):
        run_lot(make_config("mad"), cube, groups, planes, None, None, None)


@pytest.mark.parametrize("field", ["dipole_source_y", "dipole_source_flux"])
def test_dipole_sources_of_different_lengths(field):
    cfg = make_config("mad")
    setattr(cfg, field, [1.0, 2.0])                      # make_config sets one dipole source
    with pytest.raises(ValueError,
                       match="dipole_source_x, dipole_source_y and dipole_source_flux must have the same length"):
        run_with(cfg)


GPU = pytest.param(True, marks=pytest.mark.skipif(not getattr(breifast_helpers, "has_gpu", False),
                                                  reason="GPU build required"))


@pytest.mark.parametrize("use_gpu", [False, GPU])
@pytest.mark.parametrize("halfsize, n_values", [(3, 0), (3, 48), (3, 50), (2 ** 31 - 1, 9)])
def test_fixed_kernel_of_the_wrong_size(halfsize, n_values, use_gpu):
    """A fixed beam kernel must hold (2 * fixed_halfsize + 1)^2 values, checked when the run is built on either
    backend. The largest half size overflows 2 * fixed_halfsize + 1 in 32 bits."""
    cfg = make_config("mad")
    cfg.fixed_beam = True
    cfg.fixed_halfsize = halfsize
    cfg.fixed_kernel = [1.0] * n_values
    _, images = make_inputs()
    with pytest.raises(ValueError, match=r"fixed_kernel must hold \(2 \* fixed_halfsize \+ 1\)\^2 values"):
        make_run(cfg, [images], use_gpu=use_gpu)


@pytest.mark.parametrize("use_gpu", [False, GPU])
def test_slice_weights_summing_to_zero(use_gpu):
    with pytest.raises(ValueError, match="have no weight"):
        run_with(weights=np.zeros(NFREQ, np.float32), use_gpu=use_gpu)


@pytest.mark.parametrize("use_gpu", [GPU])
def test_gpu_rms_box_too_large(use_gpu):
    cfg = make_config("rms")
    cfg.ny, cfg.boxsize = 2049, 515
    with pytest.raises(ValueError, match="takes boxes of at most 513"):
        run_with(cfg, use_gpu=use_gpu)


@pytest.mark.parametrize("use_gpu", [False, GPU])
def test_largest_max_sigma_bin(use_gpu):
    """At max_sigma_bin = 1536 the GPU's three block histograms take 36 KiB of shared memory, under the 48 KiB a
    kernel launches with by default along with its static shared memory."""
    cfg = make_config("mad")
    cfg.max_sigma_bin = 1536
    run_with(cfg, use_gpu=use_gpu)


def test_u_slot_is_the_plane_slot():
    """P is formed in its own slot, so its U slot must be another one."""
    with pytest.raises(ValueError, match="u_index is the slot P is formed in"):
        run_with(stokes_index=0, u_index=0)


def test_unknown_plane_key_in_a_lot():
    cube, groups, planes = make_lot()
    planes[1]["bmja"] = planes[1].pop("bmaj")
    with pytest.raises(ValueError, match="planes: unknown key bmja"):
        run_lot(make_config("mad"), cube, groups, planes, None, None, None)


def test_two_planes_on_the_same_slot_in_a_lot():
    """Two planes writing into the same (stokes_index, time_index) slot would race."""
    cube, groups, planes = make_lot()
    planes.append(dict(planes[0]))
    with pytest.raises(ValueError, match="two planes have the same stokes_index and time_index"):
        run_lot(make_config("mad"), cube, groups, planes, None, None, None)


@pytest.mark.parametrize("p_slot, u_slot", [(0, 1), (1, 0)])
def test_p_plane_reading_a_slot_another_plane_writes_in_a_lot(p_slot, u_slot):
    """A P plane formed in p_slot while another plane processes it (a Q plane), or reading as U a slot another plane
    processes (a U plane), would race: the lot has a plane on each slot at every time."""
    cube, groups, planes = make_lot()
    for plane in planes:
        if plane["stokes_index"] == p_slot:
            plane["u_index"] = u_slot
    with pytest.raises(ValueError, match="a P plane reads a U slot that a plane writes into"):
        run_lot(make_config("mad"), cube, groups, planes, None, None, None)


def unaligned(a):
    """A copy of `a` whose data starts one byte past an aligned address."""
    buf = np.zeros(a.nbytes + 1, np.uint8)
    out = buf[1:].view(a.dtype).reshape(a.shape)
    out[...] = a
    assert not out.flags.aligned
    return out


ALIGNED_MESSAGE = "the array's data is not aligned to its dtype"


@pytest.mark.parametrize("name", ["mean_image", "selfnoise"])      # a (nfreq, ny, nx) image and a (ny, nx) one
def test_unaligned_image(name):
    _, images = make_inputs()
    images[name] = unaligned(images[name])
    with pytest.raises(ValueError, match=f"{name}: {ALIGNED_MESSAGE}"):
        make_run(make_config("mad"), [images])


def test_unaligned_cube():
    cube, images = make_inputs()
    with pytest.raises(ValueError, match=f"cube: {ALIGNED_MESSAGE}"):
        run_plane(make_run(make_config("mad"), [images]), unaligned(cube))


def test_unaligned_cube_in_a_lot():
    cube, groups, planes = make_lot()
    with pytest.raises(ValueError, match=f"cube: {ALIGNED_MESSAGE}"):
        run_lot(make_config("mad"), unaligned(cube), groups, planes, None, None, None)


@pytest.mark.parametrize("name", ["spvar_sum", "spvar_counts", "pb_var_counts"])
def test_unaligned_accumulator(name):
    cube, groups, planes = make_lot()
    accumulators, pb_ivar, maxima = make_accumulators()
    accumulators[0][name] = unaligned(accumulators[0][name])
    with pytest.raises(ValueError, match=f"{name}: {ALIGNED_MESSAGE}"):
        run_lot(make_config("mad"), cube, groups, planes, accumulators, pb_ivar, maxima)


def test_unaligned_weights():
    with pytest.raises(ValueError, match=f"weights: {ALIGNED_MESSAGE}"):
        run_with(weights=unaligned(np.ones(NFREQ, np.float32)))


@pytest.mark.parametrize("estimator", ["gmad", "thermal", "RMS", ""])
def test_unknown_noise_estimator(estimator):
    cfg = make_config("mad")
    with pytest.raises(ValueError, match='noise_estimator must be "rms" or "mad"'):
        cfg.noise_estimator = estimator


@pytest.mark.parametrize("estimator", ["rms", "mad"])
def test_known_noise_estimator(estimator):
    cfg = make_config("mad")
    cfg.noise_estimator = estimator
    assert cfg.noise_estimator == estimator


def test_negative_weight():
    with pytest.raises(ValueError, match="weights: the weights must be non-negative numbers"):
        run_with(weights=np.array([1.0, -1.0], np.float32))
    with pytest.raises(ValueError, match="weights: the weights must be non-negative numbers"):
        run_with(weights=np.array([1.0, np.nan], np.float32))
    run_with(weights=np.array([1.0, 0.5], np.float32))


def test_negative_weight_in_a_lot():
    cube, groups, planes = make_lot()
    planes[0]["weights"] = np.array([1.0, -1.0], np.float32)
    with pytest.raises(ValueError, match="weights: the weights must be non-negative numbers"):
        run_lot(make_config("mad"), cube, groups, planes, None, None, None)


def test_boxsize_too_large():
    """The donut width 2 * (boxsize // 2) + 1 must stay within 16 bits, so that its square fits in 32."""
    _, images = make_inputs()
    cfg = make_config("mad")
    cfg.boxsize = 65536
    with pytest.raises(ValueError, match="boxsize must be at most 65535"):
        make_run(cfg, [images])
    cfg.boxsize = 65535
    make_run(cfg, [images])
