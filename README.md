# pah-decompose

Decomposes 5-28 µm spectra of galaxies into dust continuum, PAH features and extinction, and gives PAH band ratios with
and without a correction for the extinction.

The model is

    (modified blackbodies from 35 to 1200 K + a 5000 K blackbody + Drude profiles) × attenuation

All amplitudes come from non-negative least squares. The optical depth at 9.7 µm and the exact shapes of the features
between 5.9 and 13 µm are fitted around that. Emission lines are masked.

![Fit of a synthetic spectrum](https://raw.githubusercontent.com/atul10j/pah-decompose/main/example.png)

## Install

Python 3.9 or later:

```
pip install pah-decompose
```

## Use

```
pah-decompose spectrum.dat --z 0.005 --geometry screen --mc 12 --out results
```

The input has three columns: observed wavelength (µm), flux density (Jy) and error (Jy). The results are a table with the optical
depth, the band fluxes and the ratios 6.2/7.7, 11.3/7.7, 6.2/11.3 and 11.0/11.3, a file with the model components, and a figure.
`--geometry mixed` mixes the dust with the emitting gas instead of placing it in front.

In a copy of this repository, `python example.py` recovers known ratios from a synthetic spectrum.

## Notes

- PAH features: central wavelengths and widths of [Smith et al. (2007)](https://doi.org/10.1086/510549), plus narrow
  components at 6.02, 6.19, 6.27, 11.00 and 11.20 µm for the higher resolution of the MIRI MRS.
- Extinction: Milky Way average curve of [Gordon et al. (2021)](https://doi.org/10.3847/1538-4357/ac00b7). A file with two
  columns, wavelength (µm) and extinction in any unit, can be given with `--curve`.
- Errors include a floor of 2 % of the flux. The Monte Carlo errors describe noise only. The choice of extinction curve and
  geometry can matter more, so compare `screen` and `mixed`.
- Extinction and the depth of the gap between the 8 and 11 µm features are partly degenerate when the silicate absorption is weak.

## Tests

```
git clone https://github.com/atul10j/pah-decompose.git
cd pah-decompose
pip install -e ".[test]"
pytest
```

## Author

Atul Kumar Singh

## License

MIT, see `LICENSE`.
