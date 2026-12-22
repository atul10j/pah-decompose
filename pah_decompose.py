"""Decompose 5-28 micron spectra into dust continuum, PAH features and extinction.

Model:  (modified blackbodies 35-1200 K + 5000 K blackbody + Drude PAH features) x attenuation

  - all amplitudes come from non-negative least squares
  - the optical depth at 9.7 micron, and the centres (+-0.06 micron) and widths (+-25 %) of the
    features between 5.9 and 13 micron, are found by non-linear least squares around that
  - emission lines are masked (+-600 km/s) and the spectrum is averaged onto a 0.01 micron grid

Command line
  python pah_decompose.py SPECTRUM --z 0.005 [--curve G21 | --curve FILE] [--geometry screen | mixed]
         [--mc 12] [--out results]

SPECTRUM is a text file: observed wavelength (micron), flux density (Jy), error (Jy).
Band fluxes are in W m^-2; "int" is corrected for the fitted attenuation, "obs" is not.
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import least_squares, nnls

C_KMS, C_UM = 2.99792458e5, 2.99792458e14
START, END, STEP = 5.0, 28.0, 0.01

# central wavelength (micron) and fractional FWHM: Smith et al. (2007), Table 3 ...
SMITH07 = [(5.27, .034), (5.70, .035), (6.22, .030), (6.69, .070), (7.42, .126), (7.60, .044), (7.85, .053),
           (8.33, .050), (8.61, .039), (10.68, .020), (11.23, .012), (11.33, .032), (11.99, .045), (12.62, .042),
           (12.69, .013), (13.48, .040), (14.04, .016), (14.19, .025), (15.90, .020), (16.45, .014), (17.04, .065),
           (17.375, .012), (17.87, .016), (18.92, .019)]
# ... plus narrow components that are resolved at the resolution of the MIRI MRS
EXTRA = [(6.02, .016), (6.19, .016), (6.27, .020), (11.00, .009), (11.20, .005)]
FEATURES = sorted(SMITH07 + EXTRA)
BANDS = {"6.2": [6.19, 6.22, 6.27], "7.7": [7.42, 7.60, 7.85], "8.6": [8.61], "11.0": [11.00],
         "11.3": [11.20, 11.23, 11.33], "12.7": [12.62, 12.69]}
RATIOS = [("6.2", "7.7"), ("11.3", "7.7"), ("6.2", "11.3"), ("11.0", "11.3")]
TEMPERATURES = [35, 40, 50, 65, 90, 135, 200, 300, 500, 800, 1200]
# rest wavelengths of the emission lines to mask
LINES = [5.0531, 5.1287, 5.3403, 5.447, 5.503, 5.5112, 5.6099, 5.9082, 6.1086, 6.636, 6.9095, 6.9853, 7.3178,
         7.4599, 7.5025, 7.6524, 7.8145, 7.9016, 8.0251, 8.7601, 8.9914, 9.5267, 9.6649, 10.5105, 11.3087, 12.2786,
         12.3719, 12.8136, 13.1022, 13.521, 14.3217, 14.3678, 15.5551, 17.0348, 17.885, 17.936, 18.713, 19.062,
         22.925, 24.3175, 25.8903, 25.9883, 28.2188]


# ---------------------------------------------------------------- ingredients

def g21_average(wave):
    """A(lambda)/A(V) of the Milky Way average curve of Gordon et al. (2021)."""
    def modified_drude(amp, x0, gamma0, asym):
        gamma = 2 * gamma0 / (1 + np.exp(asym * (wave - x0)))
        return amp * (gamma / x0)**2 / ((wave / x0 - x0 / wave)**2 + (gamma / x0)**2)
    return (0.366 * wave**-1.48 + modified_drude(0.06893, 9.865, 2.507, -0.232)
            + modified_drude(0.02684, 19.973, 16.989, -0.273))


def extinction_curve(name="G21"):
    """Function A(lambda)/A(9.7): the built-in G21 curve or a two-column file (micron, any scale)."""
    if name == "G21":
        return lambda wave: g21_average(wave) / g21_average(9.7)
    x, y = np.loadtxt(name, usecols=(0, 1), unpack=True)
    order = np.argsort(x)
    return lambda wave: np.interp(wave, x[order], y[order]) / np.interp(9.7, x[order], y[order])


def planck(wave, temperature):
    """Blackbody B_nu in arbitrary units."""
    return wave**-3.0 / np.expm1(np.clip(14387.77 / (wave * temperature), 1e-9, 700))


def drude(wave, centre, width):
    """Drude profile with unit peak; ``width`` is FWHM / centre."""
    return width**2 / ((wave / centre - centre / wave)**2 + width**2)


def prepare(wave, flux, err, z=0.0):
    """Shift to rest wavelengths, cut to 5-28 micron, mask lines and average onto the grid."""
    w = wave / (1 + z)
    keep = (w >= START) & (w <= END) & np.isfinite(flux) & np.isfinite(err)
    for line in LINES:
        keep &= np.abs(w / line - 1) > 600 / C_KMS
    w, f, e = w[keep], flux[keep], err[keep]
    if len(w) == 0:
        raise ValueError(f"no data between {START} and {END} micron (rest)")
    index = np.floor((w - START) / STEP).astype(int)
    count = np.bincount(index)
    ok = count > 0
    w, f, e = (np.bincount(index, weights=a)[ok] / count[ok] for a in (w, f, e))
    return w, f, e / np.sqrt(count[ok])


# ---------------------------------------------------------------- the fit

class Decomposition:
    """Fit of one prepared spectrum; call ``run`` and then read ``tau``, ``bands`` and ``components``."""

    def __init__(self, wave, flux, err, curve=None, geometry="screen", floor=0.02):
        if geometry not in ("screen", "mixed"):
            raise ValueError("geometry must be 'screen' or 'mixed'")
        self.wave, self.flux, self.err, self.geometry = wave, flux, err, geometry
        self.sigma = np.sqrt(err**2 + (floor * flux)**2)
        self.k = (curve or extinction_curve())(wave)
        shapes = [planck(wave, t) * (9.7 / wave)**2 for t in TEMPERATURES] + [planck(wave, 5000.0)]
        self.continuum = np.array([s / s.max() for s in shapes]).T
        self.centre0 = np.array([f[0] for f in FEATURES])
        self.width0 = np.array([f[1] for f in FEATURES])
        self.free = (self.centre0 > 5.9) & (self.centre0 < 13.0)

    def attenuation(self, tau, k=None):
        depth = tau * (self.k if k is None else k)
        if self.geometry == "screen":
            return np.exp(-depth)
        return np.where(depth > 1e-6, -np.expm1(-depth) / np.maximum(depth, 1e-12), 1.0)

    def _shapes(self, p):
        n = self.free.sum()
        centre, width = self.centre0.copy(), self.width0.copy()
        centre[self.free] += p[1:1 + n]
        width[self.free] *= p[1 + n:]
        return centre, width

    def _solve(self, p):
        centre, width = self._shapes(p)
        pah = np.array([drude(self.wave, c, w) for c, w in zip(centre, width)]).T
        design = np.hstack([self.continuum, pah]) * self.attenuation(p[0])[:, None]
        amplitude, _ = nnls(design / self.sigma[:, None], self.flux / self.sigma)
        return amplitude, design

    def _residual(self, p):
        amplitude, design = self._solve(p)
        return (design @ amplitude - self.flux) / self.sigma

    def run(self, start=None):
        n = self.free.sum()
        fixed = np.r_[np.zeros(n), np.ones(n)]
        if start is None:
            grid = np.linspace(0, 4, 21)
            start = np.r_[grid[np.argmin([np.sum(self._residual(np.r_[t, fixed])**2) for t in grid])], fixed]
        lo = np.r_[0.0, np.full(n, -0.06), np.full(n, 0.75)]
        hi = np.r_[8.0, np.full(n, 0.06), np.full(n, 1.25)]
        self.p = least_squares(self._residual, np.clip(start, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), diff_step=2e-3,
                               x_scale=np.r_[1.0, np.full(n, 0.02), np.full(n, 0.1)], max_nfev=12).x
        self.amplitude, design = self._solve(self.p)
        self.model = design @ self.amplitude
        self.tau = self.p[0]
        self.chi2 = np.mean(((self.model - self.flux) / self.sigma)**2)
        return self

    @property
    def bands(self):
        """{band: (intrinsic, observed)} fluxes in W m^-2."""
        centre, width = self._shapes(self.p)
        peak = self.amplitude[self.continuum.shape[1]:]
        intrinsic = np.pi / 2 * C_UM * peak * 1e-26 * width / centre
        observed = intrinsic * self.attenuation(self.tau, np.interp(centre, self.wave, self.k))
        out = {}
        for band, members in BANDS.items():
            i = [int(np.argmin(np.abs(self.centre0 - m))) for m in members]
            out[band] = (intrinsic[i].sum(), observed[i].sum())
        return out

    @property
    def components(self):
        """Continuum and PAH spectra (Jy), both as observed, and the PAH spectrum before attenuation."""
        centre, width = self._shapes(self.p)
        n = self.continuum.shape[1]
        pah = np.array([drude(self.wave, c, w) for c, w in zip(centre, width)]).T @ self.amplitude[n:]
        att = self.attenuation(self.tau)
        return dict(continuum=self.continuum @ self.amplitude[:n] * att, pah=pah * att, pah_intrinsic=pah)


def ratios(bands):
    out = {}
    for a, b in RATIOS:
        for k, kind in enumerate(("int", "obs")):
            out[f"{a}/{b} {kind}"] = bands[a][k] / bands[b][k] if bands[b][k] > 0 else np.nan
    return out


def decompose(wave, flux, err, z=0.0, curve=None, geometry="screen", clip=4.0):
    """Prepare and fit a spectrum. Points far above the first fit (unlisted lines) are dropped once."""
    w, f, e = prepare(wave, flux, err, z)
    first = Decomposition(w, f, e, curve, geometry).run()
    r = (f - first.model) / first.sigma
    ok = r < clip * 1.4826 * np.median(np.abs(r - np.median(r)))
    return Decomposition(w[ok], f[ok], e[ok], curve, geometry).run(start=first.p)


def monte_carlo(fit, curve=None, n=12, seed=0):
    """Scatter of tau and of the ratios when the model is refitted with noise like the residuals."""
    rng = np.random.default_rng(seed)
    local = np.sqrt(np.convolve((fit.flux - fit.model)**2, np.ones(201) / 201, mode="same"))
    draws = []
    for _ in range(n):
        d = Decomposition(fit.wave, fit.model + rng.normal(size=len(local)) * local, fit.err, curve,
                          fit.geometry).run(start=fit.p)
        draws.append({"tau": d.tau, **ratios(d.bands)})
    return {k: np.std([d[k] for d in draws], ddof=1) for k in draws[0]}


# ---------------------------------------------------------------- command line

def plot(fit, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = fit.components
    fig, (ax, low) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True, height_ratios=[4, 1])
    ax.plot(fit.wave, fit.flux * 1e3, color="0.6", lw=1.5, label="data")
    ax.plot(fit.wave, fit.model * 1e3, "k", lw=0.8, label="model")
    ax.plot(fit.wave, parts["continuum"] * 1e3, color="#D55E00", lw=1, label="continuum")
    ax.plot(fit.wave, parts["pah"] * 1e3, color="#0072B2", lw=1, label="PAH features")
    ax.set_ylabel("Flux density (mJy)")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    low.plot(fit.wave, 100 * (fit.flux / fit.model - 1), color="0.3", lw=0.7)
    low.axhline(0, color="k", lw=0.5)
    low.set(xlabel="Rest wavelength (µm)", ylabel="residual (%)", ylim=(-10, 10))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spectrum")
    p.add_argument("--z", type=float, default=0.0, help="redshift (default 0)")
    p.add_argument("--curve", default="G21", help="G21, or a file with wavelength (micron) and extinction")
    p.add_argument("--geometry", choices=("screen", "mixed"), default="screen")
    p.add_argument("--mc", type=int, default=12, help="refits for the errors of the ratios (0: none)")
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    curve = extinction_curve(args.curve)
    wave, flux, err = np.loadtxt(args.spectrum, usecols=(0, 1, 2), unpack=True)
    fit = decompose(wave, flux, err, args.z, curve, args.geometry)
    errors = monte_carlo(fit, curve, args.mc) if args.mc > 1 else {}

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, os.path.splitext(os.path.basename(args.spectrum))[0])
    values = {"tau": fit.tau, **ratios(fit.bands)}
    with open(stem + "_results.csv", "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["quantity", "value", "error"])
        out.writerows([[k, f"{v:.4g}", f"{errors[k]:.2g}" if k in errors else ""] for k, v in values.items()])
        out.writerows([[f"F({b}) {kind} W m-2", f"{v:.4e}", ""] for b, pair in fit.bands.items()
                       for kind, v in zip(("int", "obs"), pair)])
    parts = fit.components
    np.savetxt(stem + "_model.dat", np.c_[fit.wave, fit.flux, fit.model, parts["continuum"], parts["pah"],
                                          parts["pah_intrinsic"]], fmt="%.6e",
               header="rest_wave_um data model continuum pah pah_intrinsic (Jy)")
    plot(fit, stem + ".png", f"{os.path.basename(args.spectrum)}: tau(9.7) = {fit.tau:.2f}, {args.geometry}")
    print(f"tau(9.7) = {fit.tau:.2f}, chi2/N = {fit.chi2:.2f} (with a 2 % error floor)")
    for k, v in values.items():
        if k != "tau":
            print(f"  {k:14s} {v:.3f}" + (f" +- {errors[k]:.3f}" if k in errors else ""))
    print("results in", args.out)


if __name__ == "__main__":
    main()
