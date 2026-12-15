"""SpectronRun and process_plane_spectron refuse, with a ValueError naming the argument, the inputs the kernels
cannot take."""
import numpy as np
import pytest

from test_spectron_layout import NFREQ, SLICES, make_config, make_inputs, make_run
from test_spectron_lot import make_lot, run_lot

breifast_helpers = pytest.importorskip("breifast_helpers")


def run_with(cfg=None, group=0, stokes_index=0, u_index=None, nonzero_gate=np.ones(NFREQ, bool),
             weights=np.ones(NFREQ, np.float32), chanwidth=np.ones(NFREQ, np.float32)):
    cube, images = make_inputs()
    cfg = cfg if cfg is not None else make_config("mad")
    return breifast_helpers.process_plane_spectron(
        make_run(cfg, [images], chanwidth=chanwidth), cube, group, stokes_index, u_index, nonzero_gate, weights,
        np.full(NFREQ, 1.2, np.float32), np.full(NFREQ, 1.0, np.float32), np.zeros(NFREQ, np.float32),
        [5.0] * len(SLICES))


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


def test_group_outside_the_run():
    # run_with's run has one group
    with pytest.raises(ValueError, match="group: outside the run's groups"):
        run_with(group=1)


def test_unknown_group_key():
    _, images = make_inputs()
    images["snr_cutof"] = images.pop("snr_cutoff")
    with pytest.raises(ValueError, match="unknown key snr_cutof"):
        make_run(make_config("mad"), [images])


@pytest.mark.parametrize("name", ["nonzero_gate", "weights", "chanwidth"])
def test_per_channel_input_is_required(name):
    with pytest.raises(ValueError, match=f"{name}: required, got None"):
        run_with(**{name: None})


@pytest.mark.parametrize("name", ["nonzero_gate", "weights"])
def test_per_channel_plane_input_is_required_in_a_lot(name):
    cube, groups, planes = make_lot()
    planes[3][name] = None
    with pytest.raises(ValueError, match=f"{name}: required, got None"):
        run_lot(make_config("mad"), cube, groups, planes, None, None)


@pytest.mark.parametrize("field", ["dip_y", "dip_flux"])
def test_dipole_sources_of_different_lengths(field):
    cfg = make_config("mad")
    setattr(cfg, field, [1.0, 2.0])                      # make_config sets one dipole source
    with pytest.raises(ValueError, match="dip_x, dip_y and dip_flux must have the same length"):
        run_with(cfg)
