import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import example as ex
import pah_decompose as pd


@pytest.fixture(scope="module")
def fit():
    return pd.decompose(*ex.synthetic(), z=ex.Z)


def test_known_input_is_recovered(fit):
    assert fit.tau == pytest.approx(ex.TAU, abs=0.1)
    r = pd.ratios(fit.bands)
    assert r["6.2/7.7 int"] == pytest.approx(ex.true_ratio("6.2", "7.7"), rel=0.05)
    assert r["11.3/7.7 int"] == pytest.approx(ex.true_ratio("11.3", "7.7"), rel=0.07)
    assert fit.chi2 < 1.5


def test_attenuation_lowers_the_band_in_the_silicate_feature(fit):
    r = pd.ratios(fit.bands)
    assert r["11.3/7.7 obs"] < r["11.3/7.7 int"]
    for intrinsic, observed in fit.bands.values():
        assert 0 <= observed <= intrinsic


def test_components_add_up(fit):
    parts = fit.components
    assert np.allclose(parts["continuum"] + parts["pah"], fit.model)
    assert (fit.amplitude >= 0).all()


def test_extinction_curves(tmp_path):
    curve = pd.extinction_curve()
    assert curve(9.7) == pytest.approx(1.0)
    assert curve(np.array([7.0]))[0] < 0.5
    grid = np.linspace(4, 30, 500)
    np.savetxt(tmp_path / "c.txt", np.c_[grid, 3 * curve(grid)][::-1])
    assert np.allclose(pd.extinction_curve(tmp_path / "c.txt")(grid), curve(grid), rtol=2e-3)


def test_geometries():
    w = np.linspace(5, 28, 200)
    screen, mixed = (pd.Decomposition(w, np.ones(200), np.ones(200), geometry=g) for g in ("screen", "mixed"))
    assert np.allclose(mixed.attenuation(0.0), 1.0) and np.allclose(screen.attenuation(0.0), 1.0)
    assert (mixed.attenuation(3.0) >= screen.attenuation(3.0)).all()
    with pytest.raises(ValueError):
        pd.Decomposition(w, w, w, geometry="slab")


def test_prepare_masks_lines_and_bins():
    w = np.arange(12.5, 13.1, 0.001) * 1.01
    f = np.ones_like(w)
    f[np.abs(w / 1.01 / 12.8136 - 1) * pd.C_KMS < 300] = 50
    wave, flux, err = pd.prepare(w, f, np.full_like(w, 0.1), z=0.01)
    assert np.allclose(flux, 1.0)
    assert np.median(err) == pytest.approx(0.1 / np.sqrt(10), rel=0.1)
    with pytest.raises(ValueError):
        pd.prepare(w * 0 + 2.0, f, f)


def test_command_line(tmp_path):
    np.savetxt(tmp_path / "s.dat", np.array(ex.synthetic()).T)
    pd.main([str(tmp_path / "s.dat"), "--z", str(ex.Z), "--mc", "2", "--geometry", "mixed", "--out", str(tmp_path)])
    text = (tmp_path / "s_results.csv").read_text()
    assert "tau," in text and "F(7.7) obs W m-2" in text
    assert (tmp_path / "s.png").exists() and np.loadtxt(tmp_path / "s_model.dat").shape[1] == 6
