# Kasina Session Runner (v0.5)

The laptop app used to run the recording sessions of the fire kasina EEG pilot. It shows the researcher's script, times every block, collects the ratings, and records the EEG from a g.tec Unicorn BCI Core-8 headset with an event code at every block boundary and logged event. After a session it aligns these events with the EEG and writes one EEG file per task.

The runner was built for this study and has been used for one data collection (19 participants, October 2026). It is shared as used, so that the protocol can be run the same way in a follow-up study. Expect to adapt the script, timings and montage to your own study.

## Files

| File | What it does |
|---|---|
| `start.command` (Mac), `start.bat` (Windows) | Starts the helper (`helper.py`) and opens the runner in Chrome at http://localhost:8765 |
| `headset.command`, `headset.py` | Finds the headset over Bluetooth, shows the live signal for contact checks and records the raw EEG with a marker column to `data/eeg_raw/` |
| `helper.py` | Local server for the app: saves sessions, receives event codes, checks that the EEG file is growing and that the codes arrive, and cuts the task files at the end |
| `app/` | The browser app (script, timers, ratings, participant list) |
| `montage.txt` | Electrode labels in device channel order |

## Requirements

- Chrome and Python 3.10 or newer. The first run creates local Python environments and installs `pylsl` and g.tec's g.Pype package, which takes a few minutes.
- The pilot study ran on a Mac. `start.bat` starts the app on Windows, but there is no Windows starter for the headset window, so on Windows `headset.py` has to be run by hand in an environment with g.Pype; this has not been tested.
- A g.tec Unicorn BCI Core-8, charged on its base station. It does not need to be paired; the software finds it by scanning.
- On a Mac, Terminal needs Bluetooth permission (System Settings → Privacy & Security → Bluetooth). Without it the headset is never found and no error is shown.

To rehearse without a headset, run `bash headset.command --test`, which streams a simulated 10 Hz signal. If more than one headset is switched on nearby, choose one with `bash headset.command --serial=<serial>`.

## Montage

`montage.txt` gives the electrode labels in device channel order. In the pilot study this was:

`Fp1/ch1, PO7/ch2, O1/ch3, Fz/ch4, Pz/ch5, O2/ch6, PO8/ch7, Oz/ch8`

The headset window, the raw file and the task files all use these labels. If you move electrodes, edit this one line. Without the file, `helper.py` falls back to the headset's default labels.

## Running a session

1. Double-click `start.command` and `headset.command`, and keep both Terminal windows open during the session.
2. **Participants:** add each person as a code (`sub01`, `sub02`, …) and record their practice sessions. The number of practice sessions is set by `PRACTICE_SESSIONS` at the top of `app/app.js` (2 in the pilot study). Keep the list linking names to codes outside the app.
3. **Session:** choose the participant, complete the check-in, fit the headset and press **Start session**. EEG recording starts automatically.
4. The researcher reads each instruction aloud from the **SAY** panel and presses the button (or Space) to start each timer. A bell ends each timed block.

The session runs in this order:

| Block | Length | Ratings afterwards |
|---|---|---|
| Check-in | – | Sleepiness (Karolinska Sleepiness Scale, 1–9) |
| Eyes-closed rest | 5 min | Sleepiness |
| Eyes-open rest, eyes on the unlit candle | 5 min | Sleepiness |
| Guided body scan | 5 min | Attention (1–10), sleepiness |
| Lighting the candle | – | – |
| Kasina rounds | until about 5 min of nimitta has been collected | Attention, vividness and stability (1–10) after each round; sleepiness after the last round |
| Journal or spoken report | – | – |

The order of the two rest blocks is counterbalanced: each new participant gets the order that has been used less often so far, and the Ready screen has a **Swap** button for exceptions, which is logged.

**Kasina rounds.** Each round is a 90-s gaze at the flame, a bell and a close cue, the nimitta with the eyes closed, and three ratings. Eye closure and eye opening are logged with a click (any mouse button, or F/J). Participants can click themselves, or the researcher presses **M** to log the event on their behalf; this is recorded as "researcher". In the pilot study the researcher logged both events, the end of the nimitta from the participant's spoken report. The panel on the right shows the nimitta time collected so far. Press **End kasina after this round** (or E) to finish after the current round.

**Rehearsal.** Settings → Quick mode shortens every timed block to 10 s. Settings → Test mode starts without a headset. Both mark the session `_TEST`.

## What is saved

Each session is saved to `data/<code>_<date>_<time>/`. The `data/` folder holds participant data and must not be committed.

| File | Content |
|---|---|
| `eeg_data_<date>_<time>_<code>_<task>_<n>.csv` | EEG for one task window: time, 8 channels (µV, 250 Hz, raw, unfiltered) and marker |
| `eeg_session.csv` | The whole session from the headset file |
| `eeg_alignment.json`, `eeg_codes.csv` | Which headset file was used, how well the event codes matched, and every code sent |
| `eeg.csv` | The runner's own backup copy of the EEG |
| `markers.csv` | Every event with its time on the EEG clock |
| `segments.csv` | Start, end and length of each task window |
| `kasina_rounds.csv` | Per round: gaze length, nimitta length, ratings and who logged the clicks |
| `task_ratings.csv`, `sleepiness.csv` | Body-scan attention and sleepiness ratings with their times |
| `clicks.csv` | Every click and who made it |
| `checkin.csv`, `journal.txt`, `notes.txt`, `session.json` | Check-in answers, the journal, the researcher's notes and flags, and everything in one file |

Task windows for the rests and the body scan run from timer start to timer end, so the spoken instruction is excluded. `kasina_candle_<n>` runs from gaze start to eye closure, and `kasina_nimitta_<n>` from eye closure to eye opening.

Event codes written into the EEG file:

| Code | Event | Code | Event |
|---|---|---|---|
| 1 / 2 | session start / end | 41 | kasina gaze start |
| 3 | session resumed | 42 | eyes closed |
| 11 / 12 | eyes-closed rest start / end | 43 | eyes open |
| 21 / 22 | eyes-open rest start / end | 44 | gaze end (90-s bell) |
| 31 / 32 | body scan start / end | 70 / 71 | journal start / end |
| 40 | candle lit | 80 / 81 / 90 | pause / resume / problem flagged |

## If something goes wrong

- **Headset not found:** check that it is on and charged and that Terminal has Bluetooth permission, then close the headset window and start `headset.command` again. If the headset drops out mid-session, start `headset.command` again; the runner's EEG card shows when the file stops growing.
- **"Helper isn't responding":** the `start.command` window was closed. Start it again and reload the page.
- **The laptop crashed or the page reloaded:** open the Session tab and choose **Continue it**. The interrupted block restarts from the beginning, and a resume marker is logged.
- Keep the laptop plugged in. The app asks Chrome to keep the screen on during a session.

## Licence

MIT, as for the rest of this repository (see `LICENSE` in the repository root).
