# Data layout

Set `KASINA_DATA` to a folder with one subfolder per participant, named `subXX_<date>_<time>` (for example `sub10_2026oct23_1454`). The pipeline reads these files from each participant folder:

| File | Content | Read by |
|---|---|---|
| `eeg_session.csv` | Continuous 8-channel EEG of the whole session (250 Hz, µV), with the marker channel written by the session runner | `01_clean.py` |
| `segments.csv` | One row per task segment: task, round, start and end on the EEG clock | `01_clean.py` |
| `markers.csv` | Event log (block starts and ends, eye closure, reported fade) | `01_clean.py` |
| `kasina_rounds.csv` | Gaze and nimitta durations and the ratings after each round | `02_features.py` |
| `sleepiness.csv` | Karolinska Sleepiness Scale ratings at check-in and after each block | `02_features.py` |
| `task_ratings.csv` | Body-scan attention rating (later participants only) | `02_features.py` |
| `checkin.csv` | Hours slept, sleepiness at check-in and rest order | `02_features.py`, `08_exploratory_ratings.py` |

`kasina_dataframe.xlsx` (optional, private) adds session metadata and group-level descriptors; the analyses run without it.

## Sharing raw data

Raw recordings are shared only on request, and only for the participants who consented to data sharing (12 of 19). Before sharing, remove free-text and personal fields: the `notes`, `substances_24h` and caffeine fields of `checkin.csv`, `notes.txt`, `journal.txt` (transcripts of the spoken reports), `session.json` if it contains names, and any file that links participant codes to identities.
