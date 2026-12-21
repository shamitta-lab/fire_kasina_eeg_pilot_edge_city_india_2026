# Derived data

De-identified derived data for all 19 participants, labelled by participant code only. These are the same values as in Supplementary Data 1 of the paper (sheets S1–S3).

| File | Content |
|---|---|
| `conditions.csv` | One row per participant × condition: epochs kept, analysed time, periodic and total alpha (several definitions), aperiodic parameters, frontal theta, eye activity, sleepiness and ratings |
| `segments.csv` | One row per task segment (each kasina round has a candle and a nimitta segment), with the same measures |
| `epochs.csv` | One row per 4-s epoch: time in segment, rejection flags, eye activity and alpha |
| `variables.csv` | Definitions of the columns |
| `spectra/subXX_spectra.npz` | Mean spectra per condition (`rest_closed`, `rest_open`, `bodyscan`, `candle`, `nimitta`) for the posterior region (`post`: O1, Oz, O2, PO7, PO8), the electrode set named in the pre-data-collection post (`pre`: Oz, PO7, PO8, Pz) and Fz (`fz`): Welch PSD (`__post_psd`, on `freqs`), FOOOF-flattened spectrum (`__post_flat`, on `fooof_freqs`) and IRASA fractal and total spectra (`__irasa_fractal`, `__irasa_total`, on `irasa_freqs`); `iaf` is the individual alpha frequency (Hz) |

Load a spectrum file with `numpy.load("spectra/sub09_spectra.npz")`.

Every value reported in the paper can be checked against these tables and the statistical results in Supplementary Data 1. Rerunning the full pipeline (`01_clean.py` onwards) needs the raw recordings, which are available on request for the 12 participants who consented to data sharing (see the main README).
