"""Build a synthetic galaxy spectrum with known band ratios and recover them."""
import shutil

import numpy as np

import pah_decompose as pd

TAU, Z = 1.2, 0.005
# input: peak intensities of the PAH features (Jy) and dust temperatures with their peak flux (Jy)
PEAKS = {5.27: .010, 5.70: .012, 6.22: .085, 6.69: .015, 7.42: .040, 7.60: .110, 7.85: .100, 8.33: .020, 8.61: .065,
         11.23: .090, 11.33: .085, 11.99: .030, 12.62: .045, 12.69: .015, 13.48: .012, 16.45: .012, 17.04: .020}
DUST = {65: .30, 135: .13, 300: .03}


def synthetic(noise=0.004, seed=3):
    """Observed wavelength (micron), flux density and error (Jy)."""
    rest = np.arange(4.95, 28.1, 0.0025)
    widths = dict(pd.SMITH07)
    flux = sum(a * pd.drude(rest, c, widths[c]) for c, a in PEAKS.items())
    for t, peak in DUST.items():
        s = pd.planck(rest, t) * (9.7 / rest)**2
        flux = flux + peak * s / s.max()
    flux = flux * np.exp(-TAU * pd.extinction_curve()(rest))
    for line in (6.9853, 12.8136, 15.5551, 18.713):
        flux = flux + 0.15 * np.exp(-0.5 * ((rest / line - 1) * pd.C_KMS / 90)**2)
    err = noise * flux
    return rest * (1 + Z), flux + np.random.default_rng(seed).normal(size=len(rest)) * err, err


def true_ratio(a, b):
    widths = dict(pd.SMITH07)
    total = lambda band: sum(PEAKS.get(c, 0) * widths.get(c, 0) / c for c in pd.BANDS[band])
    return total(a) / total(b)


if __name__ == "__main__":
    np.savetxt("example_spectrum.dat", np.array(synthetic()).T)
    pd.main(["example_spectrum.dat", "--z", str(Z), "--mc", "8", "--out", "example_results"])
    shutil.copy("example_results/example_spectrum.png", "example.png")
    print(f"input: tau {TAU}, 6.2/7.7 {true_ratio('6.2', '7.7'):.3f}, 11.3/7.7 {true_ratio('11.3', '7.7'):.3f}")
