# Fire kasina EEG pilot: analysis code and derived data

Analysis code for

> Skov-Andersen PM, Maneewong T. *Seeing with the eyes closed: posterior alpha power during fire kasina meditation.* Manuscript, 2026. Preprint: [link to be added]

Nineteen meditators were recorded with an eight-channel EEG headset (g.tec Unicorn BCI Core-8) during eyes-closed rest, eyes-open rest, a guided body scan and rounds of fire kasina, in which a candle flame is gazed at for 90 s and its after-image (the *nimitta*) is then held with the eyes closed. The primary outcome is periodic posterior alpha: aperiodic-removed (FOOOF) log10 power within the individual alpha frequency ± 2 Hz over O1, Oz, O2, PO7 and PO8. The scripts in this repository take the raw recordings to every number, table and figure in the paper.

The predictions were posted before data collection: <https://reflectionsofaidiculousman.substack.com/p/seeing-with-the-eyes-closed-fire> (18 October 2026). This was a public statement of predictions, not a formal preregistration.

## Requirements

Python 3.10 or later and the packages in `requirements.txt` (the versions used for the paper are pinned):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Main packages: MNE-Python (filtering, bridging check, montage, cluster-based permutation test), FOOOF (spectral parameterisation), YASA (IRASA), SciPy (Welch spectra, permutation tests, bootstrap), statsmodels (mixed models, multiple-comparison corrections), pingouin (paired tests, Bayes factors, equivalence tests, repeated-measures correlation), NumPy, pandas and Matplotlib. Figures use the Open Sans font in `fonts/`.

## Data

The scripts expect a data folder, set with the environment variable `KASINA_DATA` (default: the folder that holds the scripts). See `data/README.md` for the layout of the participant folders.

* **Raw EEG.** De-identified raw recordings of the 12 participants who consented to data sharing are available from the corresponding author on reasonable request. The other seven participants did not consent to sharing of their raw EEG.
* **Derived data.** `data/derived/` holds the values per condition, per segment and per epoch and the mean spectra per condition for all 19 participants (see `data/derived/README.md`). The same values and every statistical result are in Supplementary Data 1 of the paper.
* **Statistical results.** `data/results/Supplementary_Data_1.xlsx` is Supplementary Data 1 of the paper: the derived data, every statistical test, the multiple-comparison families and the coded features of the spoken reports, with a sheet that defines each variable.
* **Spoken reports.** Transcripts are not shared. `phenomenology/phenomenology_codes.csv` lists the coded features per participant, and `phenomenology/codebook.md` defines the codes.

## Running the analysis

```bash
export KASINA_DATA=/path/to/data        # Windows PowerShell: $env:KASINA_DATA = "C:\path\to\data"
python 00_design_figure.py              # Figure 1 (needs no data)
python 01_clean.py                      # cleaning and epoching, all participants
python 02_features.py                   # spectra, FOOOF, IRASA, band power, eye activity
python 03_main_analyses.py
python 04_secondary_prespecified.py
python 05_secondary_drowsiness.py
python 06_secondary_frontal_theta.py
python 07_exploratory.py
python 08_exploratory_ratings.py
python 10_aftereffect_checks.py
python 11_timecourse_cutoff.py
python 03_main_analyses.py              # again, to add the after-the-dip row to Figure S1
python 12_late_vividness.py
python 13_phenomenology.py
python 14_multiplicity.py
```

Each step reads only the output of the steps before it. Outputs go to `KASINA_DATA/clean`, `KASINA_DATA/features` and `KASINA_DATA/results`. Steps 1 and 2 can be run in batches on a slow computer, for example `python 01_clean.py --match sub09,sub10`.

The mixed models use a participant (cluster) bootstrap with 2,000 resamples, which takes a while. The bootstrap can be cached and resumed: `bash run_boot_step.sh 04_secondary_prespecified` runs the script for up to three minutes and prints `DONE` or `CONTINUE`; repeat until it prints `DONE`. Cached and uncached runs give identical results.

Script 09 (descriptive case studies) is not part of the paper and is not included.

## Scripts and outputs

| Script | What it does | Paper |
|---|---|---|
| `kasina_common.py` | Outcome definitions, statistics helpers (paired tests, corrections, repeated-measures correlation, participant bootstrap) and figure style | – |
| `00_design_figure.py` | Session timeline, one kasina round, electrode montage | Figure 1 |
| `01_clean.py` | Masks railed and flat stretches, 1–40 Hz FIR filter, 4-s epochs, rejection, eye activity, bridging check | Methods; Supplementary Tables S1–S2 |
| `02_features.py` | Welch spectra, FOOOF and IRASA, individual alpha frequency, per-epoch, per-segment and per-condition features | Methods |
| `03_main_analyses.py` | H1, H3, manipulation check, robustness variants, segment-level mixed model | Figure 2, Table 3, Figure S1 |
| `04_secondary_prespecified.py` | H2 (vividness within people) and the time course within rounds | Figure 3, Figure S2 |
| `05_secondary_drowsiness.py` | First round only, drift across rounds, sleepiness | Figure 4 |
| `06_secondary_frontal_theta.py` | Periodic frontal midline theta | Figure S3 |
| `07_exploratory.py` | Cluster-based permutation test, aperiodic exponent, vividness between people, nimitta vs visual conditions | Figures 5 and 6 |
| `08_exploratory_ratings.py` | Correlations between self-report measures; vividness–alpha correlation adjusted for sleepiness | Figure S4 |
| `10_aftereffect_checks.py` | Early and late nimitta, gaze and nimitta, duration, 33–40 Hz by site | Figures S5 and S8 |
| `11_timecourse_cutoff.py` | Decay-to-plateau model of the early dip, leave-one-out cutoffs, H1 after the cutoff | Figure S6 |
| `12_late_vividness.py` | Vividness analyses with data after the early dip | Figure S7 |
| `13_phenomenology.py` | Counts of features in the spoken reports; drawings | Figure 7, Figure S9 |
| `14_multiplicity.py` | Holm correction within families of tests; Benjamini–Hochberg check | Supplementary Methods S9 |

## Session runner

`session_runner/` contains the laptop app used to run the recording sessions: it shows the researcher's script, times each block, collects the ratings and records the EEG from the g.tec Unicorn BCI Core-8 with an event code at every block boundary and logged event. See `session_runner/README.md`.

## Analysis tiers

1. **Main, prespecified:** H1 (nimitta < eyes-closed rest) and H3 (body scan does not lower alpha relative to eyes-closed rest; equivalence test against ±0.5 d_z and Bayes factor), with eyes-closed vs eyes-open rest as a manipulation check. Nimitta vs body scan is reported but was not prespecified.
2. **Secondary, prespecified:** H2 (within-person vividness) and whether alpha recovers as the nimitta fades.
3. **Secondary, added:** drowsiness checks (the condition order was fixed) and frontal midline theta.
4. **Exploratory:** full-spectrum cluster test, aperiodic exponent, vividness between people, nimitta vs candle gaze and eyes-open rest, self-report correlations, after-effect checks, the time course of the early dip, the 33–40 Hz check, vividness after the early dip and the coding of the spoken reports.

Mixed-model p-values and CIs come from the participant bootstrap. Holm correction is applied within families of tests that answer one question; the families are listed in `14_multiplicity.py` and in the paper.

## Per-participant rules

* `sub09` followed an earlier protocol (seven shorter rounds, absorption and difficulty ratings instead of vividness and stability). Included in all analyses except those that use the ratings.
* `sub18` never perceived a nimitta and is excluded from all nimitta analyses.
* `sub22` did not report when the nimitta faded; only the first 120 s of that nimitta are analysed, and the round is excluded from duration statistics.

## Deviations from the posted plan

Two practice sessions instead of three; 90-s gaze instead of two minutes; rounds continued until about 5 minutes of nimitta (median 2 rounds) instead of three fixed cycles; ratings on 1–10 instead of 0–10; eyes-closed rest first for the first four participants and counterbalanced afterwards; posterior region O1, Oz, O2, PO7, PO8 (the post named Oz, PO7, PO8, Pz, which is kept as a sensitivity analysis). Gel bridging between posterior electrodes means only one averaged posterior signal is analysed.

## Citation

See `CITATION.cff`. Please cite the paper when you use this code.

## Licence

Code: MIT licence (`LICENSE`). Fonts: Open Sans, SIL Open Font License 1.1 (`fonts/OFL.txt`).

## Use of AI tools

The code was written and checked with the help of Claude (Anthropic). The authors reviewed the code and the results.
