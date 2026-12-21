#!/usr/bin/env python3
"""
01_clean.py - STEP 1 of the fire kasina EEG pipeline: data cleaning only.

Reads the Fire Kasina Runner output and writes cleaned, epoched EEG. No spectral
analysis happens here; run 02_features.py on the output.

Input  : <root>/sub*_*/ with eeg_session.csv, segments.csv, markers.csv
Output : <root>/clean/
    <sub>_clean_epochs.npz   data  float32 (n_kept, 8, 1000)  1-40 Hz, uV, mastoid ref
                             valid bool (n_kept, 8)  channel usable in that epoch
                             eye   float32 (n_kept, 1000)  Fp1 0.3-4 Hz (eye signal)
                             ch_names, sfreq
    <sub>_epochs_meta.csv    every epoch (kept + rejected): segment, condition, round,
                             timing, p2p, eye metrics, reject reason, npz_index (-1 if rejected)
    <sub>_segments.csv       analysed window per segment (+ notes, exclusion flags)
    <sub>_clean_qc.png       QC figure
    clean_summary.csv        per participant: bad channels, masked time, bridging, kept epochs
    bridging_summary.csv     electrical distance (median, uV^2) per channel pair

Montage (device order): Fp1, PO7, O1, Fz, Pz, O2, PO8, Oz
    Fp1 = eye channel only; O1, Oz, O2, PO7, PO8 = posterior ROI; Pz rejection + separate;
    Fz frontal (theta), not used for rejection.

Steps per session
 1. Sample mask per channel: railed (|x| >= RAIL_UV) or flat (1-s SD < 0.5 uV), dilated by
    MASK_PAD_S; masked stretches interpolated before filtering, treated as missing after
    (a channel is dropped only for the epochs it is bad in).
 2. 1-40 Hz zero-phase FIR on the whole continuous session; Fp1 0.3-4 Hz copy.
 3. Whole-session bad channels: masked > CHANNEL_BAD_FRAC of analysed time, or (non-eye)
    SD > NOISY_RATIO x median SD and > NOISY_MIN_UV on eyes-closed segments.
 4. Bridging: mne.preprocessing.compute_bridged_electrodes on the two rest blocks.
 5. Segments from segments.csv: + SKIP_START_S at every start; candle gaze ends at the
    90-s bell; nimitta ends TRIM_END_NIMITTA_S before the eyes-open click; sub22 nimitta
    cropped to 120 s; sub18 nimitta flagged exclude.
 6. Fixed EPOCH_LEN-s epochs inside segments.
 7. Rejection: p2p > REJECT_P2P_UV or < FLAT_REJECT_UV on any valid ROI/Pz channel, or
    < MIN_ROI_CH valid ROI channels.

Usage: python 01_clean.py [--root <data folder>] [--match sub09,sub20]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

EYE_CH = "Fp1"
ROI_CHS = ["O1", "Oz", "O2", "PO7", "PO8"]
PZ_CH = "Pz"
THETA_CH = "Fz"
REJ_CHS = ROI_CHS + [PZ_CH]

SFREQ = 250.0
RAIL_UV = 199_000.0
FLAT_WIN_S, FLAT_UV = 1.0, 0.5
MASK_PAD_S = 2.0
CHANNEL_BAD_FRAC = 0.5
NOISY_RATIO, NOISY_MIN_UV = 3.0, 20.0
L_FREQ, H_FREQ = 1.0, 40.0
EYE_BAND = (0.3, 4.0)
EPOCH_LEN = 4.0
SKIP_START_S = 3.0
TRIM_END_NIMITTA_S = 2.0
REJECT_P2P_UV = 150.0
FLAT_REJECT_UV = 0.5
MIN_ROI_CH = 3

EXCLUDE_NIMITTA = {"sub18": "never perceived a nimitta"}
CROP_NIMITTA_S = {"sub22": 120.0}

TASK_TO_COND = {"rest_closed": "rest_closed", "rest_open": "rest_open",
                "bodyscan": "bodyscan", "kasina_candle": "candle",
                "kasina_nimitta": "nimitta"}
COND_ORDER = ["rest_closed", "rest_open", "bodyscan", "candle", "nimitta"]
COND_COLORS = {"rest_closed": "#7a3b8f", "rest_open": "#2a78b5",
               "bodyscan": "#3a9a5b", "candle": "#e08a1e", "nimitta": "#c8372d"}


def dilate(mask, pad):
    if not mask.any() or pad <= 0:
        return mask
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    n = len(mask)
    i = np.arange(n)
    return (c[np.minimum(n, i + pad + 1)] - c[np.maximum(0, i - pad)]) > 0


def sample_mask(raw_uv):
    n, nch = raw_uv.shape
    railed = np.abs(raw_uv) >= RAIL_UV
    w = int(FLAT_WIN_S * SFREQ)
    nb = n // w
    flat = np.zeros_like(railed)
    sd = raw_uv[:nb * w].reshape(nb, w, nch).std(axis=1)
    flat[:nb * w] = np.repeat(sd < FLAT_UV, w, axis=0)
    pad = int(MASK_PAD_S * SFREQ)
    return np.column_stack([dilate(railed[:, c] | flat[:, c], pad) for c in range(nch)])


def fill_masked(raw_uv, mask):
    x = raw_uv.copy()
    idx = np.arange(len(x))
    for c in range(x.shape[1]):
        m = mask[:, c]
        if m.all():
            x[:, c] = 0.0
        elif m.any():
            x[m, c] = np.interp(idx[m], idx[~m], x[~m, c])
    return x


def read_csv_if(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def build_segments(folder, sub, t):
    seg = pd.read_csv(os.path.join(folder, "segments.csv"))
    mk = read_csv_if(os.path.join(folder, "markers.csv"))
    gaze_end = {}
    if mk is not None:
        for _, r in mk.iterrows():
            m = re.fullmatch(r"kasina_gaze_end_(\d+)", str(r["marker"]))
            if m:
                gaze_end[int(m.group(1))] = float(r["lsl_time"])
    rows = []
    for _, r in seg.iterrows():
        cond = TASK_TO_COND.get(r["task"])
        if cond is None:
            continue
        n = int(r["number"])
        start, end = float(r["start_lsl"]), float(r["end_lsl"])
        note = []
        if cond == "candle" and n in gaze_end and start < gaze_end[n] < end:
            end = gaze_end[n]
            note.append("ends at 90-s bell")
        if cond == "nimitta":
            if sub in CROP_NIMITTA_S:
                end = min(end, start + CROP_NIMITTA_S[sub])
                note.append(f"cropped to first {CROP_NIMITTA_S[sub]:g} s")
            end -= TRIM_END_NIMITTA_S
        a = int(np.searchsorted(t, start + SKIP_START_S))
        b = int(np.searchsorted(t, end))
        exclude = cond == "nimitta" and sub in EXCLUDE_NIMITTA
        rows.append(dict(participant=sub, segment=len(rows) + 1, condition=cond,
                         round=n if cond in ("candle", "nimitta") else np.nan,
                         seg_start_s=round(start - t[0], 3),
                         seg_dur_s=round(float(r["end_lsl"]) - float(r["start_lsl"]), 3),
                         analysed_s=round(max(0, b - a) / SFREQ, 3), a=a, b=b,
                         exclude=exclude, exclude_reason=EXCLUDE_NIMITTA.get(sub, "") if exclude else "",
                         seg_note="; ".join(note)))
    return pd.DataFrame(rows)


def bridging(raw, segs, names):
    rest = segs[segs.condition.isin(["rest_closed", "rest_open"])]
    if not len(rest):
        return [], {}
    pieces = [raw.copy().crop(tmin=r.a / SFREQ, tmax=(r.b - 1) / SFREQ) for r in rest.itertuples()]
    rr = mne.concatenate_raws(pieces) if len(pieces) > 1 else pieces[0]
    try:
        bridged_idx, ed = mne.preprocessing.compute_bridged_electrodes(rr, verbose=False)
    except Exception as e:  # noqa: BLE001
        print(f"   bridging check failed: {e}")
        return [], {}
    med = np.nanmedian(ed, axis=0)
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = med[i, j] if np.isfinite(med[i, j]) else med[j, i]
            pairs[f"{names[i]}-{names[j]}"] = v
    return [(names[i], names[j]) for i, j in bridged_idx], pairs


def qc_figure(sub, meta, segs, data, valid, names, bads, bridged, out_png):
    fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    kept = meta[meta.kept]
    roi = [names.index(c) for c in ROI_CHS if c in names]
    a = ax[0, 0]
    if len(data):
        f, p = welch(data, fs=SFREQ, nperseg=500, noverlap=250, axis=-1)
        p = np.where(valid[:, :, None], p, np.nan)
        for c in COND_ORDER:
            sel = (kept.condition == c).to_numpy()
            if sel.any():
                ps = np.nanmean(p[sel][:, roi, :], axis=(0, 1))
                a.semilogy(f[(f >= 1) & (f <= 40)], ps[(f >= 1) & (f <= 40)], color=COND_COLORS[c],
                           label=f"{c} (n={sel.sum()})")
        a.axvspan(8, 13, color="0.93", zorder=0)
        a.legend(frameon=False, fontsize=8)
    a.set(title="Posterior ROI spectrum per condition (kept epochs, QC only)", xlabel="Hz", ylabel="uV^2/Hz")
    for a, col, title in [(ax[0, 1], "max_p2p_rej_uv", f"Max p2p on ROI+Pz per epoch (limit {REJECT_P2P_UV:g} uV)"),
                          (ax[1, 0], "eye_p2p_uv", f"Eye activity per epoch ({EYE_CH} 0.3-4 Hz p2p)")]:
        for s in segs.itertuples():
            a.axvspan(s.a / SFREQ, s.b / SFREQ, alpha=0.12, color=COND_COLORS[s.condition], lw=0)
        a.plot(meta.loc[meta.kept, "t_session_s"], meta.loc[meta.kept, col], "o", ms=3, color="0.25")
        a.plot(meta.loc[~meta.kept, "t_session_s"], meta.loc[~meta.kept, col], "x", ms=4, color="#c8372d")
        if col == "max_p2p_rej_uv":
            a.axhline(REJECT_P2P_UV, color="#c8372d", lw=1, ls="--")
        a.set(title=title, xlabel="time in session (s)", ylabel="uV")
    a = ax[1, 1]
    cs = [c for c in COND_ORDER if c in set(meta.condition)]
    tot = [int((meta.condition == c).sum()) for c in cs]
    kp = [int(((meta.condition == c) & meta.kept).sum()) for c in cs]
    xx = np.arange(len(cs))
    a.bar(xx, tot, color="0.85")
    a.bar(xx, kp, color=[COND_COLORS[c] for c in cs])
    for i, (t_, k) in enumerate(zip(tot, kp)):
        a.text(i, t_, f"{k}/{t_}", ha="center", va="bottom", fontsize=9)
    a.set_xticks(xx, cs)
    br = ", ".join(f"{p}-{q}" for p, q in bridged) or "none"
    a.set(title=f"Kept epochs | bad channels: {', '.join(bads) or 'none'}\nbridged: {br}", ylabel="epochs")
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{sub} - cleaning QC")
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def clean_session(folder, outdir):
    sub = os.path.basename(os.path.normpath(folder)).split("_")[0]
    e = pd.read_csv(os.path.join(folder, "eeg_session.csv"))
    chcols = [c for c in e.columns if "/" in c]
    names = [c.split("/")[0] for c in chcols]
    t = e["lsl_time"].to_numpy()
    raw_uv = e[chcols].to_numpy(float)
    del e

    mask = sample_mask(raw_uv)
    filled = fill_masked(raw_uv, mask)
    filled -= filled.mean(axis=0)
    raw = mne.io.RawArray(filled.T * 1e-6, mne.create_info(names, SFREQ, "eeg"), verbose=False)
    raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
    raw_bridge = raw.copy()
    raw.filter(L_FREQ, H_FREQ, fir_design="firwin", phase="zero", verbose=False)
    x = raw.get_data().T * 1e6
    sos = butter(2, EYE_BAND, btype="band", fs=SFREQ, output="sos")
    eye = sosfiltfilt(sos, filled[:, names.index(EYE_CH)]) if EYE_CH in names else np.zeros(len(x))

    segs = build_segments(folder, sub, t)

    in_seg = np.zeros(len(x), bool)
    for s in segs.itertuples():
        in_seg[s.a:s.b] = True
    reasons, masked_s = {}, {}
    for ci, n in enumerate(names):
        frac = mask[in_seg, ci].mean() if in_seg.any() else 0.0
        masked_s[n] = round(mask[in_seg, ci].sum() / SFREQ, 1)
        if frac > CHANNEL_BAD_FRAC:
            reasons[n] = f"railed/flat {frac:.0%} of analysed time"
    ec = np.zeros(len(x), bool)
    for s in segs[segs.condition.isin(["rest_closed", "nimitta"])].itertuples():
        ec[s.a:s.b] = True
    if not ec.any():
        ec = in_seg
    sd = np.array([x[ec & ~mask[:, ci], ci].std() if (ec & ~mask[:, ci]).any() else np.nan
                   for ci in range(len(names))])
    non_eye = [i for i, n in enumerate(names) if n != EYE_CH and n not in reasons]
    med = np.nanmedian(sd[non_eye])
    for ci, n in enumerate(names):
        if n not in reasons and n != EYE_CH and sd[ci] > NOISY_RATIO * med and sd[ci] > NOISY_MIN_UV:
            reasons[n] = f"noisy (SD {sd[ci]:.0f} uV vs median {med:.0f})"
    bads = sorted(reasons)
    good = np.array([n not in bads for n in names])

    bridged, ed_pairs = bridging(raw_bridge, segs, names)

    L = int(EPOCH_LEN * SFREQ)
    rej_idx = [names.index(c) for c in REJ_CHS if c in names]
    roi_idx = [names.index(c) for c in ROI_CHS if c in names]
    rows, kept_data, kept_valid, kept_eye = [], [], [], []
    for s in segs.itertuples():
        st, k = s.a, 0
        while st + L <= s.b:
            sl = slice(st, st + L)
            valid = good & ~mask[sl].any(axis=0)
            p2p = np.ptp(x[sl], axis=0)
            vr = [i for i in rej_idx if valid[i]]
            reason = ""
            if sum(valid[i] for i in roi_idx) < MIN_ROI_CH:
                reason = "too few valid ROI channels"
            elif vr and p2p[vr].max() > REJECT_P2P_UV:
                reason = f"p2p > {REJECT_P2P_UV:g} uV"
            elif vr and p2p[vr].min() < FLAT_REJECT_UV:
                reason = "flat"
            idx = -1
            if reason == "":
                idx = len(kept_data)
                kept_data.append(x[sl].T.astype(np.float32))
                kept_valid.append(valid.copy())
                kept_eye.append(eye[sl].astype(np.float32))
            rows.append(dict(participant=sub, segment=s.segment, condition=s.condition, round=s.round,
                             exclude=s.exclude, epoch_in_segment=k,
                             t_in_segment_s=round((st - s.a) / SFREQ + SKIP_START_S, 3),
                             t_session_s=round(st / SFREQ, 3),
                             max_p2p_rej_uv=round(float(p2p[vr].max()), 1) if vr else np.nan,
                             fz_p2p_uv=round(float(p2p[names.index(THETA_CH)]), 1) if THETA_CH in names else np.nan,
                             eye_p2p_uv=float(np.ptp(eye[sl])),
                             eye_rms_uv=float(np.sqrt(np.mean(eye[sl] ** 2))),
                             channels_missing=",".join(n for i, n in enumerate(names) if not valid[i] and n not in bads),
                             kept=reason == "", reject_reason=reason, npz_index=idx))
            st += L
            k += 1
    meta = pd.DataFrame(rows)
    data = np.stack(kept_data) if kept_data else np.zeros((0, len(names), L), np.float32)
    valid = np.stack(kept_valid) if kept_valid else np.zeros((0, len(names)), bool)
    eyes = np.stack(kept_eye) if kept_eye else np.zeros((0, L), np.float32)

    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, f"{sub}_clean_epochs.npz"), data=data, valid=valid, eye=eyes,
                        ch_names=np.array(names), sfreq=SFREQ)
    meta.to_csv(os.path.join(outdir, f"{sub}_epochs_meta.csv"), index=False)
    segs.to_csv(os.path.join(outdir, f"{sub}_segments.csv"), index=False)
    qc_figure(sub, meta, segs, data, valid, names, bads, bridged, os.path.join(outdir, f"{sub}_clean_qc.png"))

    summary = dict(participant=sub, folder=os.path.basename(os.path.normpath(folder)),
                   session_min=round(len(x) / SFREQ / 60, 1),
                   bad_channels="; ".join(f"{k}: {v}" for k, v in reasons.items()) or "none",
                   masked_s_per_channel="; ".join(f"{k} {v}" for k, v in masked_s.items() if v > 0) or "none",
                   bridged_pairs=", ".join(f"{p}-{q}" for p, q in bridged) or "none",
                   n_bridged_pairs=len(bridged), epochs_total=len(meta), epochs_kept=int(meta.kept.sum()),
                   rejected_p2p=int(meta.reject_reason.str.startswith("p2p").sum()),
                   rejected_flat=int((meta.reject_reason == "flat").sum()),
                   rejected_roi=int((meta.reject_reason == "too few valid ROI channels").sum()),
                   epochs_with_missing_channel=int((meta.kept & (meta.channels_missing != "")).sum()))
    for c in COND_ORDER:
        if c in set(meta.condition):
            m = meta.condition == c
            summary[f"kept_{c}"] = f"{int((m & meta.kept).sum())}/{int(m.sum())}"
    return summary, dict(participant=sub, **{k: round(float(v), 2) for k, v in ed_pairs.items()})


def save_merged(rows, path, replace):
    new = pd.DataFrame(rows)
    if replace and os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.participant.isin(new.participant)], new], ignore_index=True)
    new.sort_values("participant").to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("KASINA_DATA", os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--outdir", default=None, help="default: <root>/clean")
    ap.add_argument("--match", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    outdir = os.path.abspath(args.outdir or os.path.join(root, "clean"))
    folders = sorted(d for d in glob.glob(os.path.join(root, "sub*_*"))
                     if os.path.exists(os.path.join(d, "eeg_session.csv")))
    if args.match:
        keys = args.match.split(",")
        folders = [d for d in folders if any(os.path.basename(d).startswith(k) for k in keys)]
    if not folders:
        sys.exit(f"No session folders in {root}")
    print(f"{len(folders)} sessions | {L_FREQ:g}-{H_FREQ:g} Hz | reject p2p>{REJECT_P2P_UV:g} uV on "
          f"{'+'.join(REJ_CHS)}", flush=True)
    summ, bridge = [], []
    for d in folders:
        print(f"-> {os.path.basename(d)}", flush=True)
        s, b = clean_session(d, outdir)
        summ.append(s)
        bridge.append(b)
        print(f"   kept {s['epochs_kept']}/{s['epochs_total']} | bad: {s['bad_channels']} | "
              f"bridged pairs: {s['n_bridged_pairs']}", flush=True)
    save_merged(summ, os.path.join(outdir, "clean_summary.csv"), bool(args.match))
    save_merged(bridge, os.path.join(outdir, "bridging_summary.csv"), bool(args.match))
    print(f"Outputs in: {outdir}")


if __name__ == "__main__":
    main()
