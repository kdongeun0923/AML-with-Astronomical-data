# Applied Machine Learning with Astronomical Data

How much can we learn about an object in the sky from images alone, without a spectrum?

This project uses 50,000 objects from the Sloan Digital Sky Survey (SDSS DR16) to test how well machine learning can

1. classify stars, galaxies and quasars, and
2. estimate galaxy redshift (photo-z)

using only photometry, and to find out **where and why the models fail**.

Spectra are slow and expensive to take, so most objects in large imaging surveys such as Rubin/LSST will never have one. That is why it matters how far photometry alone can go.

## Results

All scores are on a held-out test set (20% of the data).

### Classification (Random Forest, 10,000 test objects)

| Input | Accuracy | Galaxy F1 | Quasar F1 | Star F1 |
|---|---|---|---|---|
| Photometry only | 0.941 | 0.973 | 0.881 | 0.906 |
| Photometry + redshift | 0.989 | 0.991 | 0.972 | 0.999 |

The second row is a leakage check, not a better model. Redshift is measured from the same spectrum that gives the class, so the photometry-only row is the real result.

### Galaxy redshift (5,921 test galaxies)

Error per galaxy: `dz = (predicted z - true z) / (1 + true z)`

| Model | Typical error (median of abs(dz)) | Big misses (abs(dz) > 0.15) |
|---|---|---|
| Linear Regression | 0.031 | 4.5% |
| Polynomial features + Ridge (tuned) | 0.020 | 2.5% |
| MLP | 0.019 | 2.0% |
| MLP + Random Forest average | 0.017 | 2.0% |
| **Random Forest** | **0.016** | **2.0%** |

### Where and why it fails

- **Quasars** are missed most often at redshift below 0.5 (confused with galaxies) and around 2.75-3.0 (confused with stars).
- **Galaxies** are missed most often when very near (z about 0.025), near z = 0.225, and when far (z > 0.85).
- **Feature importance is not necessity.** The r magnitude has an importance of 0.733 in the Random Forest, but removing it only raises the typical error from 0.016 to 0.018.
- **Different models fail on the same galaxies.** 88 of the 117 galaxies that Random Forest badly misses are also badly missed by the MLP. This suggests that most of the remaining failures come from the limited information in the six photometric features, not from the choice of model.

## Features

| Feature | Meaning |
|---|---|
| `u_g`, `g_r`, `r_i`, `i_z` | colors: differences between neighboring SDSS filters |
| `r` | brightness in the r filter |
| `psf_minus_model` | point-like (near 0) or extended (larger): `psfMag_r - r` |

## Files

| File | Contents |
|---|---|
| [`notebook.ipynb`](notebook.ipynb) | full analysis with code, outputs, figures and notes on each hypothesis |
| [`diary/`](diary/README.md) | week-by-week research diary: hypotheses, mistakes, checks and handwritten derivations |
| [`query.sql`](query.sql) | SkyServer query used to get the data |
| [`requirements.txt`](requirements.txt) | Python packages |

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. Open [SkyServer DR16 SQL Search](https://skyserver.sdss.org/dr16/en/tools/search/sql.aspx), run `query.sql`, and download the result as CSV.
3. Save it as `Skyserver_SQL.csv` next to the notebook.
4. Run `jupyter notebook notebook.ipynb` and run all cells from the top.

The query picks a random sample, so a new download gives slightly different numbers from the ones above.

## Limitations

- One random sample and one train/test split. Cross-validation was used only to tune Polynomial + Ridge.
- Random Forest and MLP were not tuned.
- Redshift bins above z = 0.8 have fewer than 100 test galaxies each, so their miss rates are noisy.
- SDSS chose which galaxies to take spectra of by brightness and color, so these results may not carry over to galaxies without spectra.

## Ideas for next steps

- Add photometric errors, galaxy size and dust-corrected magnitudes
- Tune Random Forest and MLP with cross-validation
- Train separate models for near and far galaxies

Suggestions and corrections are welcome through Issues.

## Data credit

Data come from [SDSS Data Release 16](https://www.sdss4.org/dr16/). Please follow the SDSS [acknowledgment guidelines](https://www.sdss4.org/collaboration/citing-sdss/) if you use them.

## License

Code and text are released under the [MIT License](LICENSE). SDSS data are not included and have their own terms.
