"""process_plane_spectron refuses, with a ValueError naming the argument, the inputs its kernels cannot take."""
import numpy as np
import pytest

from test_spectron_layout import NFREQ, SLICES, make_config, make_inputs

breifast_helpers = pytest.importorskip("breifast_helpers")


def run_with(cfg=None, stokes_index=0, u_index=None):
    cube, images = make_inputs()
    cfg = cfg if cfg is not None else make_config("mad")
    return breifast_helpers.process_plane_spectron(
        cfg, cube, stokes_index, u_index, np.ones(NFREQ, bool), np.ones(NFREQ, np.float32),
        np.ones(NFREQ, np.float32), images["accept_mask"], images["mean_image"], images["snr_cutoff"],
        images["flux_cutoff"], images["selfnoise_offset"], images["dde_noise"], images["nm_noise"], None,
        images["noise_scale_sqrt"], images["selfnoise"], images["baseline_flux"],
        np.full(NFREQ, 1.2, np.float32), np.full(NFREQ, 1.0, np.float32), np.zeros(NFREQ, np.float32),
        [5.0] * len(SLICES), None, None)


@pytest.mark.parametrize("slice_", [(-1, 1, "S"), (1, 1, "S"), (1, 0, "S"), (0, NFREQ + 1, "S")])
def test_band_slice_outside_the_channels(slice_):
    cfg = make_config("mad")
    cfg.set_band_slices(SLICES[:-1] + [slice_])
    with pytest.raises(ValueError, match="band slice S has the channel range"):
        run_with(cfg)


@pytest.mark.parametrize("max_sigma_bin", [0, -3])
def test_max_sigma_bin_not_positive(max_sigma_bin):
    cfg = make_config("mad")
    cfg.max_sigma_bin = max_sigma_bin
    with pytest.raises(ValueError, match="max_sigma_bin must be positive"):
        run_with(cfg)


@pytest.mark.parametrize("stokes_index, u_index", [(1, None), (-1, None), (0, 1), (0, -1)])
def test_stokes_slot_outside_the_cube(stokes_index, u_index):
    # make_inputs' cube has one Stokes slot
    with pytest.raises(ValueError, match="stokes_index or u_index outside the cube"):
        run_with(stokes_index=stokes_index, u_index=u_index)
