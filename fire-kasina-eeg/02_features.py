#!/usr/bin/env python3
"""
02_features.py - STEP 2: spectral features from the cleaned data (clean/ -> features/).

Prespecified measure (Substack post, 18 Oct 2026): PERIODIC posterior alpha within the
individual alpha frequency (IAF) +-2 Hz, estimated with specparam/FOOOF; IRASA and plain band
power as robustness checks. The post named Oz, PO7, PO8, Pz; the final montage had five posterior
electrodes (O1, Oz, O2, PO7, PO8), which form the primary region; the post's set is a sensitivity check.

Regions
    post = O1, Oz, O2, PO7, PO8       (primary: the five posterior electrodes of the final montage)
    pre  = Oz, PO7, PO8, Pz           (sensitivity: the set named in the Substack post)
    Fz                                (frontal midline theta; secondary, not prespecified)
A region's spectrum = mean PSD of its channels that are valid in that epoch (>= 2 needed).

IAF  = centre frequency of the strongest FOOOF peak in 7-14 Hz of the person's mean
       eyes-closed-rest posterior spectrum (fallback: Welch peak 7-14 Hz). Band = IAF +-2 Hz,
       the same band for all of that person's conditions.

Per spectrum (Welch, 2-s windows, 50 % overlap; FOOOF 2-40 Hz, fixed aperiodic, peak width 1-8 Hz)
    {r}_alpha_per_iaf    mean aperiodic-removed log10 power in IAF +-2 Hz      <- PRIMARY (r = post)
    {r}_alpha_per_813    same, fixed 8-13 Hz
    {r}_alpha_log10_iaf  log10 Welch band power IAF +-2 Hz;  {r}_alpha_log10_813
    {r}_alpha_cf, {r}_alpha_pw (strongest 7-14 Hz peak), {r}_exponent, {r}_offset, {r}_r2
    post_alpha_irasa_iaf mean log10(total / fractal) in IAF +-2 Hz from IRASA (yasa.irasa,
                         2-30 Hz, 2-s windows) on the post-region time series, per epoch,
                         averaged (total and fractal PSDs) before taking the ratio
    fz_theta_per         mean aperiodic-removed log10 power 4-8 Hz at Fz (FOOOF)
    fz_theta_log10, fz_theta_rel (/1-40 Hz), fz_theta_cf/pw (strongest 4-8 Hz peak), fz_exponent, fz_r2
    fz_sd_ratio          SD of Fz / median SD of posterior channels (data-quality check)
    post_alpha_per_iaf_eyeclean  primary outcome with eye-event epochs removed in the eyes-closed
                         conditions (Fp1 0.3-4 Hz p2p > EYE_EVENT_UV = eyes moved or opened);
                         eyes-open conditions unchanged (blinks are part of those states)

Levels
    all_epochs.csv      kept epochs (FOOOF per epoch only for the post region; noisy - time courses)
    all_segments.csv    mean spectrum of each segment (rest blocks, body scan, each candle/nimitta round)
    all_conditions.csv  mean spectrum per participant x condition  (use for the main statistics)
    <sub>_spectra.npz   per condition: post / occ / Fz mean PSD, FOOOF-flattened spectra, IRASA spectra

Usage: python 02_features.py [--match sub09,sub20]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

warnings.filterwarnings("ignore")
import logging  # noqa: E402

logging.getLogger("yasa").setLevel(logging.ERROR)
import yasa  # noqa: E402
from fooof import FOOOF  # noqa: E402

ROOT = os.path.abspath(os.environ.get("KASINA_DATA", os.path.dirname(os.path.abspath(__file__))))
REGIONS = {"post": ["O1", "Oz", "O2", "PO7", "PO8"], "pre": ["Oz", "PO7", "PO8", "Pz"]}
EYE_EVENT_UV = 150.0
EYES_CLOSED = {"rest_closed", "bodyscan", "nimitta"}
FZ = "Fz"
POSTERIOR_ALL = ["O1", "Oz", "O2", "PO7", "PO8", "Pz"]
MIN_CH = 2
ALPHA_FIX, ALPHA_SEARCH, THETA, BROAD = (8.0, 13.0), (7.0, 14.0), (4.0, 8.0), (1.0, 40.0)
IAF_HALF = 2.0
WELCH_SEG_S = 2.0
FOOOF_RANGE = (2.0, 40.0)
FOOOF_SETTINGS = dict(peak_width_limits=(1.0, 8.0), max_n_peaks=4, min_peak_height=0.05,
                      aperiodic_mode="fixed", verbose=False)
IRASA_BAND, IRASA_WIN = (2.0, 30.0), 2.0
KSS_POINT = {"rest_closed": "rest_closed", "rest_open": "rest_open", "bodyscan": "bodyscan",
             "candle": "kasina", "nimitta": "kasina"}
COND_ORDER = ["rest_closed", "rest_open", "bodyscan", "candle", "nimitta"]


def bandpower(f, p, lo, hi):
    sel = (f >= lo) & (f <= hi)
    return trapezoid(p[..., sel], f[sel], axis=-1)


def region_psd(p, valid, names, chans):
    idx = [names.index(c) for c in chans if c in names and valid[names.index(c)]]
    return p[idx].mean(axis=0) if len(idx) >= MIN_CH else None


def fit_fooof(f, psd):
    if psd is None or not np.all(np.isfinite(psd)) or np.any(psd <= 0):
        return None
    fm = FOOOF(**FOOOF_SETTINGS)
    try:
        fm.fit(f, psd, list(FOOOF_RANGE))
    except Exception:  # noqa: BLE001
        return None
    return fm if fm.has_model else None


def strongest_peak(fm, lo, hi):
    pk = fm.peak_params_ if fm is not None else np.empty((0, 3))
    sel = pk[(pk[:, 0] >= lo) & (pk[:, 0] <= hi)] if len(pk) else pk
    return sel[np.argmax(sel[:, 1])] if len(sel) else (np.nan, np.nan, np.nan)


def flat_mean(fm, lo, hi):
    if fm is None:
        return np.nan
    band = (fm.freqs >= lo) & (fm.freqs <= hi)
    return float(np.mean(fm.get_data("peak", "log")[band]))  # log10 power above the aperiodic fit


def alpha_features(prefix, f, psd, band, fooof=True):
    out = {}
    if psd is None:
        return out, None
    out[f"{prefix}_alpha_log10_iaf"] = np.log10(bandpower(f, psd, *band))
    out[f"{prefix}_alpha_log10_813"] = np.log10(bandpower(f, psd, *ALPHA_FIX))
    out[f"{prefix}_alpha_rel_813"] = bandpower(f, psd, *ALPHA_FIX) / bandpower(f, psd, *BROAD)
    fm = fit_fooof(f, psd) if fooof else None
    if fooof:
        cf, pw, _ = strongest_peak(fm, *ALPHA_SEARCH)
        out.update({f"{prefix}_alpha_per_iaf": flat_mean(fm, *band), f"{prefix}_alpha_per_813": flat_mean(fm, *ALPHA_FIX),
                    f"{prefix}_alpha_cf": cf, f"{prefix}_alpha_pw": pw,
                    f"{prefix}_exponent": fm.aperiodic_params_[-1] if fm else np.nan,
                    f"{prefix}_offset": fm.aperiodic_params_[0] if fm else np.nan,
                    f"{prefix}_r2": fm.r_squared_ if fm else np.nan})
    return out, fm


def fz_features(f, psd):
    out = {}
    if psd is None:
        return out, None
    out["fz_theta_log10"] = np.log10(bandpower(f, psd, *THETA))
    out["fz_theta_rel"] = bandpower(f, psd, *THETA) / bandpower(f, psd, *BROAD)
    fm = fit_fooof(f, psd)
    cf, pw, _ = strongest_peak(fm, *THETA)
    out.update(fz_theta_per=flat_mean(fm, *THETA), fz_theta_cf=cf, fz_theta_pw=pw,
               fz_exponent=fm.aperiodic_params_[-1] if fm else np.nan, fz_r2=fm.r_squared_ if fm else np.nan)
    return out, fm


def irasa_epoch(x, sfreq):
    fr, ap, osc = yasa.irasa(x[None, :], sf=sfreq, band=IRASA_BAND, win_sec=IRASA_WIN, return_fit=False, verbose=False)
    return fr, ap[0], ap[0] + osc[0]


def irasa_ratio(fr, ap, tot, band):
    sel = (fr >= band[0]) & (fr <= band[1])
    if not np.all(ap[sel] > 0) or not np.all(tot[sel] > 0):
        return np.nan
    return float(np.mean(np.log10(tot[sel] / ap[sel])))


def ratings(folder):
    rr = None
    kr = os.path.join(folder, "kasina_rounds.csv")
    if os.path.exists(kr):
        k = pd.read_csv(kr)
        keep = ["round", "gaze_s", "nimitta_s"] + [c for c in k.columns if re.search(r"_1_10$", c)]
        rr = k[[c for c in keep if c in k.columns]].rename(columns=lambda c: f"rating_{c}" if c.endswith("_1_10") else c)
    kss = {}
    sp = os.path.join(folder, "sleepiness.csv")
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        kss = dict(zip(s["point"], pd.to_numeric(s["kss_1_9"], errors="coerce")))
    bs = np.nan
    tp = os.path.join(folder, "task_ratings.csv")
    if os.path.exists(tp):
        t = pd.read_csv(tp)
        v = t.loc[t["question"] == "bodyscan_attention", "rating_1_10"]
        bs = pd.to_numeric(v.iloc[0], errors="coerce") if len(v) else np.nan
    ro = ""
    cp = os.path.join(folder, "checkin.csv")
    if os.path.exists(cp):
        c = pd.read_csv(cp)
        ro = c["rest_order"].iloc[0] if "rest_order" in c else "closed_first"
    return rr, kss, bs, ro


def load_participants():
    path = os.path.join(ROOT, "kasina_dataframe.xlsx")
    if not os.path.exists(path):
        return None
    p = pd.read_excel(path, sheet_name="by_participant")
    cols = ["sub_id", "time_of_day", "age", "sex", "meditation_years",
            "meditation_hours_lifetime", "meditation_hours_retreat", "prior_kasina"]
    p = p[[c for c in cols if c in p.columns]].set_index("sub_id")
    if "meditation_hours_lifetime" in p:
        p.loc[p.index == "sub28", "meditation_hours_lifetime"] = np.nan    # pending re-collection
    return p


def process(sub, cleandir, outdir, participants):
    z = np.load(os.path.join(cleandir, f"{sub}_clean_epochs.npz"))
    data, valid, names, sfreq = z["data"], z["valid"], list(z["ch_names"]), float(z["sfreq"])
    meta = pd.read_csv(os.path.join(cleandir, f"{sub}_epochs_meta.csv"))
    segs = pd.read_csv(os.path.join(cleandir, f"{sub}_segments.csv"))
    kept = meta[meta.kept].sort_values("npz_index").reset_index(drop=True)
    nper = int(WELCH_SEG_S * sfreq)
    f, P = welch(data, fs=sfreq, nperseg=nper, noverlap=nper // 2, axis=-1)          # (n, ch, f)
    Pv = np.where(valid[:, :, None], P, np.nan)

    def mean_region(sel, chans):
        if not sel.any():
            return None
        Pm = np.nanmean(Pv[sel], axis=0)
        v = np.isfinite(Pm).all(axis=1)
        return region_psd(np.nan_to_num(Pm, nan=1.0), v, names, chans)

    # individual alpha frequency from eyes-closed rest
    ec = (kept.condition == "rest_closed").to_numpy()
    ec_psd = mean_region(ec, REGIONS["post"])
    fm_ec = fit_fooof(f, ec_psd)
    iaf, src = strongest_peak(fm_ec, *ALPHA_SEARCH)[0], "fooof"
    if not np.isfinite(iaf) and ec_psd is not None:
        s = (f >= ALPHA_SEARCH[0]) & (f <= ALPHA_SEARCH[1])
        iaf, src = float(f[s][np.argmax(ec_psd[s])]), "welch_peak"
    band = (iaf - IAF_HALF, iaf + IAF_HALF)

    # per-epoch: region time series for IRASA + spectral features
    post_idx = [names.index(c) for c in REGIONS["post"] if c in names]
    post_all_idx = [names.index(c) for c in POSTERIOR_ALL if c in names]
    fz_i = names.index(FZ) if FZ in names else None
    ir_fr, ir_ap, ir_tot = None, [], []
    rows = []
    for i, r in kept.iterrows():
        row = r.to_dict()
        for reg, chans in REGIONS.items():
            feats, _ = alpha_features(reg, f, region_psd(P[i], valid[i], names, chans), band, fooof=(reg == "post"))
            row.update(feats)
        if fz_i is not None and valid[i, fz_i]:
            row["fz_theta_log10"] = np.log10(bandpower(f, P[i, fz_i], *THETA))
            row["fz_theta_rel"] = bandpower(f, P[i, fz_i], *THETA) / bandpower(f, P[i, fz_i], *BROAD)
        vi = [j for j in post_idx if valid[i, j]]
        if len(vi) >= MIN_CH:
            ir_fr, ap, tot = irasa_epoch(data[i, vi].mean(axis=0).astype(float), sfreq)
            row["post_alpha_irasa_iaf"] = irasa_ratio(ir_fr, ap, tot, band)
        else:
            ap = tot = None
        ir_ap.append(ap)
        ir_tot.append(tot)
        rows.append(row)
    ep = pd.DataFrame(rows)

    def irasa_level(sel):
        idx = [k for k in np.flatnonzero(sel) if ir_ap[k] is not None]
        if not idx or ir_fr is None:
            return np.nan, None, None
        ap, tot = np.mean([ir_ap[k] for k in idx], axis=0), np.mean([ir_tot[k] for k in idx], axis=0)
        return irasa_ratio(ir_fr, ap, tot, band), ap, tot

    def level_features(sel):
        out, spec = {}, {}
        for reg, chans in REGIONS.items():
            psd = mean_region(sel, chans)
            feats, fm = alpha_features(reg, f, psd, band)
            out.update(feats)
            spec[f"{reg}_psd"] = psd
            if fm is not None:
                spec[f"{reg}_flat"] = fm.get_data("peak", "log")
                spec["fooof_freqs"] = fm.freqs
        if fz_i is not None:
            fzp = np.nanmean(Pv[sel][:, fz_i, :], axis=0) if sel.any() else None
            fzp = fzp if fzp is not None and np.all(np.isfinite(fzp)) else None
            feats, fm = fz_features(f, fzp)
            out.update(feats)
            spec["fz_psd"] = fzp
            if fm is not None:
                spec["fz_flat"] = fm.get_data("peak", "log")
            sd = data[sel].std(axis=2)            # (n, ch)
            sdv = np.where(valid[sel], sd, np.nan)
            out["fz_sd_ratio"] = float(np.nanmedian(sdv[:, fz_i]) / np.nanmedian(sdv[:, post_all_idx]))
        out["post_alpha_irasa_iaf"], ap, tot = irasa_level(sel)
        spec["irasa_fractal"], spec["irasa_total"] = ap, tot
        out["eye_p2p_uv_mean"] = kept.loc[sel, "eye_p2p_uv"].mean() if sel.any() else np.nan
        return out, spec

    seg_rows = []
    for s in segs.itertuples():
        sel = (kept.segment == s.segment).to_numpy()
        row = dict(participant=sub, segment=s.segment, condition=s.condition, round=s.round,
                   seg_dur_s=s.seg_dur_s, analysed_s=s.analysed_s, seg_note=s.seg_note,
                   exclude=s.exclude, exclude_reason=s.exclude_reason,
                   n_epochs=int((meta.segment == s.segment).sum()), n_epochs_kept=int(sel.sum()))
        if sel.any():
            row.update(level_features(sel)[0])
        seg_rows.append(row)
    sg = pd.DataFrame(seg_rows)

    cond_rows, spectra = [], {"freqs": f, "iaf": iaf}
    if ir_fr is not None:
        spectra["irasa_freqs"] = ir_fr
    for c in [c for c in COND_ORDER if c in set(segs.condition)]:
        sel = (kept.condition == c).to_numpy()
        exc = bool(segs.loc[segs.condition == c, "exclude"].any())
        row = dict(participant=sub, condition=c, n_epochs=int((meta.condition == c).sum()), n_epochs_kept=int(sel.sum()),
                   analysed_s=round(segs.loc[segs.condition == c, "analysed_s"].sum(), 1), exclude=exc,
                   exclude_reason=str(segs.loc[segs.condition == c, "exclude_reason"].fillna("").iloc[0]) if exc else "")
        if sel.any():
            feats, spec = level_features(sel)
            row.update(feats)
            if c in EYES_CLOSED:
                sel2 = sel & ~(kept["eye_p2p_uv"] > EYE_EVENT_UV).to_numpy()
                ef, _ = alpha_features("post", f, mean_region(sel2, REGIONS["post"]), band) if sel2.any() else ({}, None)
                row["post_alpha_per_iaf_eyeclean"] = ef.get("post_alpha_per_iaf", np.nan)
                row["n_epochs_eyeclean"] = int(sel2.sum())
            else:
                row["post_alpha_per_iaf_eyeclean"] = row.get("post_alpha_per_iaf", np.nan)
                row["n_epochs_eyeclean"] = int(sel.sum())
            for k, v in spec.items():
                if v is not None:
                    spectra[k if k == "fooof_freqs" else f"{c}__{k}"] = v
        cond_rows.append(row)
    cd = pd.DataFrame(cond_rows)

    folder = glob.glob(os.path.join(ROOT, f"{sub}_*"))
    rr, kss, bs, ro = ratings(folder[0]) if folder else (None, {}, np.nan, "")
    for df in (ep, sg, cd):
        df["iaf_hz"], df["iaf_source"] = iaf, src
        df["kss_after_block"] = df["condition"].map(lambda c: kss.get(KSS_POINT[c], np.nan))
        df["kss_checkin"] = kss.get("checkin", np.nan)
        df["bodyscan_attention_1_10"] = np.where(df["condition"] == "bodyscan", bs, np.nan)
        df["rest_order"] = ro
    if rr is not None:
        ep = ep.merge(rr, on="round", how="left")
        sg = sg.merge(rr, on="round", how="left")
        for col, v in rr.drop(columns=["round"]).mean(numeric_only=True).items():
            cd[f"{col}_mean"] = np.where(cd["condition"].isin(["candle", "nimitta"]), v, np.nan)
    if participants is not None and sub in participants.index:
        for df in (sg, cd):
            for col, v in participants.loc[sub].items():
                df[col] = v
    np.savez_compressed(os.path.join(outdir, f"{sub}_spectra.npz"), **spectra)
    return ep, sg, cd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default=None)
    args = ap.parse_args()
    cleandir, outdir = os.path.join(ROOT, "clean"), os.path.join(ROOT, "features")
    os.makedirs(outdir, exist_ok=True)
    subs = sorted(os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(cleandir, "*_clean_epochs.npz")))
    if args.match:
        subs = [s for s in subs if s in args.match.split(",")]
    participants = load_participants()
    out = {"all_epochs.csv": [], "all_segments.csv": [], "all_conditions.csv": []}
    for sub in subs:
        print(f"-> {sub}", flush=True)
        for key, df in zip(out, process(sub, cleandir, outdir, participants)):
            out[key].append(df)
    for key, dfs in out.items():
        new = pd.concat(dfs, ignore_index=True)
        path = os.path.join(outdir, key)
        if args.match and os.path.exists(path):
            old = pd.read_csv(path)
            if "post_alpha_per_iaf" in old:                 # only merge with files of this version
                new = pd.concat([old[~old.participant.isin(new.participant)], new], ignore_index=True)
        new.sort_values("participant", kind="stable").to_csv(path, index=False)
    print(f"Outputs in: {outdir}")


if __name__ == "__main__":
    main()
