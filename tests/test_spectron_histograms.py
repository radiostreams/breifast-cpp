"""process_plane_spectron fills the SNR histograms its histogram_detail asks for, and only those.

histogram_detail 0 fills none, 1 histogram 2 only, 2 all three; the level changes nothing else in the result.
"""
import pytest

from test_spectron_layout import assert_same, make_config, make_inputs, run

breifast_helpers = pytest.importorskip("breifast_helpers")


@pytest.mark.parametrize("estimator", ["mad", "rms"])
@pytest.mark.parametrize("detail", [0, 1])
def test_histogram_detail_below_2(estimator, detail):
    cube, images = make_inputs()
    full = run(make_config(estimator), cube.copy(), images)
    assert all(h is not None and h.any() for h in full["hist"]), "detail 2 fills the three histograms"

    cfg = make_config(estimator)
    cfg.histogram_detail = detail
    res = run(cfg, cube.copy(), images)

    assert res["hist"][0] is None and res["hist"][1] is None
    if detail == 0:
        assert res["hist"][2] is None
    else:
        assert_same(full["hist"][2], res["hist"][2], "hist[2]")
    assert_same({k: v for k, v in full.items() if k != "hist"}, {k: v for k, v in res.items() if k != "hist"})
