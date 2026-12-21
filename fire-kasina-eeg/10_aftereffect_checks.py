#!/usr/bin/env python3
"""
10_aftereffect_checks.py - EXPLORATORY (post hoc): is the nimitta effect partly an after-effect of the gaze?
And is the 33-40 Hz nimitta > body scan difference muscle or eye activity?

A1  Late-nimitta sensitivity: periodic alpha from nimitta epochs >= 60 s after eye closure only
    (FOOOF on the mean spectrum, IAF +-2 Hz, as the primary outcome), compared with eyes-closed rest and
    the body scan; the first 60 s are reported alongside. Participants need >= 5 late epochs (20 s).
A2  Gaze -> nimitta: does a bigger alpha drop during the candle gaze (candle - EO rest) predict a bigger
    drop in the nimitta that follows (nimitta - EC rest)?  Between people: Spearman on person means.
    Within people: repeated-measures correlation (rmcorr) across rounds.
A3  Nimitta duration: does suppression track how long the nimitta lasted?  Whole-round alpha and
    first-60-s alpha (whole-round means mix in more late epochs for long rounds). Between: Spearman
    on person means; within: rmcorr across rounds. sub22 excluded (no fade report).
A4  33-40 Hz: nimitta - body scan log10 power (Welch, mean over 33-40 Hz) at the posterior region, Fz and
    Fp1, per participant. Muscle (frontalis) and the saccadic spike potential are largest at frontal/
    periorbital sites, so a muscle or eye origin predicts a larger difference at Fp1 than posteriorly
    and a positive correlation between the posterior and Fp1 differences, and with the change in Fp1
    eye activity (0.3-4 Hz p2p).
Note: data are band-passed at 1-40 Hz (MNE firwin; upper transition band 40-50 Hz, -6 dB at 45 Hz), so
33-40 Hz lies inside the passband.
Holm within A1 and within each level of A2/A3 here; the full family plan (incl. A2c and A4) is applied
in 14_multiplicity.py.
Outputs  results/7_aftereffect_checks/: late_nimitta.csv, gaze_nimitta_duration.csv, hf_33_40.csv,
         aftereffect.txt, figS6_aftereffect.pdf/.png, figS7_hf_33_40.pdf/.png
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch

import kasina_common as K

sys.path.insert(0, K.CODE)
FT = importlib.import_module("02_features")

OUT = K.outdir("7_aftereffect_checks")
CLEAN = os.path.join(K.ROOT, "clean")
LATE_S, MIN_LATE_EPOCHS = 60.0, 5
HF = (33.0, 40.0)
NO_FADE = ["sub22"]
NO_NIMITTA = ["sub18"]          # never perceived a nimitta: out of every nimitta analysis here
LINES = []


BOOT = []


def log(s=""):
    print(s)
    LINES.append(s)


rmcorr = K.rmcorr  # pingouin.rm_corr


def spear(x, y):
    d = pd.concat([x, y], axis=1).dropna()
    rho, lo, hi = K.bootstrap_spearman(d.iloc[:, 0], d.iloc[:, 1])
    return dict(r=rho, ci_low=lo, ci_high=hi, p=stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[1], n=len(d))


def load_epochs(sub):
    z = np.load(os.path.join(CLEAN, f"{sub}_clean_epochs.npz"))
    data, valid, names, sfreq = z["data"], z["valid"], list(z["ch_names"]), float(z["sfreq"])
    meta = pd.read_csv(os.path.join(CLEAN, f"{sub}_epochs_meta.csv"))
    seg = pd.read_csv(os.path.join(CLEAN, f"{sub}_segments.csv"))
    kept = meta[meta.kept].sort_values("npz_index").reset_index(drop=True)
    excl = seg[seg.exclude.astype(str).str.lower() == "true"][["condition", "round"]]
    for _, r in excl.iterrows():
        kept = kept[~((kept.condition == r.condition) & (kept["round"].fillna(-1) == (r["round"] if pd.notna(r["round"]) else -1)))]
    nper = int(FT.WELCH_SEG_S * sfreq)
    f, P = welch(data, fs=sfreq, nperseg=nper, noverlap=nper // 2, axis=-1)
    Pv = np.where(valid[:, :, None], P, np.nan)
    return f, Pv, names, kept


def region(f, Pv, names, rows, chans):
    if len(rows) == 0:
        return None
    Pm = np.nanmean(Pv[rows], axis=0)
    v = np.isfinite(Pm).all(axis=1)
    return FT.region_psd(np.nan_to_num(Pm, nan=1.0), v, names, chans)


def single(f, Pv, names, rows, ch):
    if len(rows) == 0 or ch not in names:
        return None
    psd = np.nanmean(Pv[rows][:, names.index(ch), :], axis=0)
    return psd if np.isfinite(psd).all() else None


def periodic(f, psd, iaf):
    fm = FT.fit_fooof(f, psd)
    return FT.flat_mean(fm, iaf - FT.IAF_HALF, iaf + FT.IAF_HALF)


def main():
    K.setup_style()
    cd = K.load("all_conditions.csv")
    sg = K.load("all_segments.csv")
    wide = cd.pivot_table(index="participant", columns="condition", values=K.PRIMARY)
    iaf = sg.groupby("participant")["iaf_hz"].first()
    subs = sorted(cd.participant.unique())

    # ---------- per-participant epoch-level work ----------
    late_rows, round_rows, hf_rows = [], [], []
    for sub in subs:
        f, Pv, names, kept = load_epochs(sub)
        nim = kept.condition == "nimitta"
        if nim.any() and sub not in NO_NIMITTA:
            early = np.flatnonzero((nim & (kept.t_in_segment_s < LATE_S)).to_numpy())
            late = np.flatnonzero((nim & (kept.t_in_segment_s >= LATE_S)).to_numpy())
            row = dict(participant=sub, n_early=len(early), n_late=len(late))
            pe = region(f, Pv, names, early, FT.REGIONS["post"])
            row["nim_early"] = periodic(f, pe, iaf[sub]) if pe is not None else np.nan
            pl = region(f, Pv, names, late, FT.REGIONS["post"]) if len(late) >= MIN_LATE_EPOCHS else None
            row["nim_late"] = periodic(f, pl, iaf[sub]) if pl is not None else np.nan
            late_rows.append(row)
            for rd in sorted(kept.loc[nim, "round"].dropna().unique()):
                e_rd = np.flatnonzero((nim & (kept["round"] == rd) & (kept.t_in_segment_s < LATE_S)).to_numpy())
                p_rd = region(f, Pv, names, e_rd, FT.REGIONS["post"])
                l_rd = np.flatnonzero((nim & (kept["round"] == rd) & (kept.t_in_segment_s >= LATE_S)).to_numpy())
                q_rd = region(f, Pv, names, l_rd, FT.REGIONS["post"]) if len(l_rd) >= MIN_LATE_EPOCHS else None
                round_rows.append(dict(participant=sub, round=rd,
                                       nim_first60=periodic(f, p_rd, iaf[sub]) if p_rd is not None else np.nan,
                                       nim_after60=periodic(f, q_rd, iaf[sub]) if q_rd is not None else np.nan,
                                       n_after60=len(l_rd)))
        # 33-40 Hz power per condition and site
        for c in ["rest_closed", "bodyscan", "nimitta"]:
            rows_c = np.flatnonzero((kept.condition == c).to_numpy())
            if len(rows_c) == 0:
                continue
            rec = dict(participant=sub, condition=c)
            for site, chans in [("post", FT.REGIONS["post"]), ("Fz", ["Fz"]), ("Fp1", ["Fp1"])]:
                psd = region(f, Pv, names, rows_c, chans) if site == "post" else single(f, Pv, names, rows_c, chans[0])
                rec[site] = np.log10(FT.bandpower(f, psd, *HF)) if psd is not None else np.nan
            rec["eye_p2p"] = kept.loc[kept.condition == c, "eye_p2p_uv"].mean()
            hf_rows.append(rec)

    # ---------- A1 late nimitta ----------
    lt = pd.DataFrame(late_rows).set_index("participant")
    lt["ec"], lt["bs"] = wide["rest_closed"], wide["bodyscan"]
    lt.round(4).to_csv(f"{OUT}/late_nimitta.csv")
    long = pd.concat([pd.DataFrame({"participant": lt.index, "condition": c, "val": lt[col].to_numpy()})
                      for c, col in [("late", "nim_late"), ("early", "nim_early"), ("rest_closed", "ec"), ("bodyscan", "bs")]])
    a1 = K.contrast_table(long, [("late", "rest_closed", "A1"), ("late", "bodyscan", "A1"),
                                 ("early", "rest_closed", "A1b"), ("late", "early", "A1b")], "val")
    log(f"A1. Late nimitta (>= {LATE_S:.0f} s after eye closure, >= {MIN_LATE_EPOCHS} epochs); "
        f"{int(lt.nim_late.notna().sum())} participants with late data (median {int(lt.n_late.median())} late epochs)")
    for _, r in a1.iterrows():
        log(f"  {r.contrast:<22} n={int(r.n)} {r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] d_z {r.dz:+.2f} "
            f"p {r.p_t:.4f} (Holm {r.p_t_holm:.4f}) BF10 {r.bf10:.3g}  lower in {int(r.n - r.n_a_gt_b)}/{int(r.n)}")
    a1.round(5).to_csv(f"{OUT}/late_nimitta_contrasts.csv", index=False)

    # ---------- A2 / A3 ----------
    seg = sg[~sg.exclude.astype(str).str.lower().eq("true") & ~sg.participant.isin(NO_NIMITTA)]
    cand = seg[seg.condition == "candle"][["participant", "round", K.PRIMARY]].rename(columns={K.PRIMARY: "candle"})
    nimr = seg[seg.condition == "nimitta"][["participant", "round", K.PRIMARY, "nimitta_s"]].rename(columns={K.PRIMARY: "nimitta"})
    rd = nimr.merge(cand, on=["participant", "round"], how="left").merge(pd.DataFrame(round_rows), on=["participant", "round"], how="left")
    rd["eo"] = rd.participant.map(wide["rest_open"])
    rd["ec"] = rd.participant.map(wide["rest_closed"])
    rd["candle_drop"] = rd.candle - rd.eo           # more negative = bigger drop during gaze
    rd["nim_drop"] = rd.nimitta - rd.ec             # more negative = bigger drop during nimitta
    rd["nim_drop_first60"] = rd.nim_first60 - rd.ec
    rd["nim_drop_after60"] = rd.nim_after60 - rd.ec
    rd.loc[rd.participant.isin(NO_FADE), "nimitta_s"] = np.nan
    rd.round(4).to_csv(f"{OUT}/gaze_nimitta_duration.csv", index=False)
    pm = rd.groupby("participant")[["candle_drop", "nim_drop", "nim_drop_first60", "nimitta_s"]].mean()

    res = []
    for test, x, y in [("A2 candle drop vs nimitta drop", "candle_drop", "nim_drop"),
                       ("A3 duration vs nimitta drop (whole round)", "nimitta_s", "nim_drop"),
                       ("A3 duration vs nimitta drop (first 60 s)", "nimitta_s", "nim_drop_first60")]:
        res.append(dict(test=test, level="between (person means, Spearman)", **spear(pm[x], pm[y])))
        res.append(dict(test=test, level="within (rmcorr across rounds)", **rmcorr(rd, x, y)))
    rt = pd.DataFrame(res)
    rt["p_holm"] = np.nan
    for lev in rt.level.unique():
        idx = rt.index[rt.level == lev]
        rt.loc[idx, "p_holm"] = K.holm(rt.loc[idx, "p"].to_numpy())
    rt.round(4).to_csv(f"{OUT}/gaze_duration_correlations.csv", index=False)
    # A2b: both candle and nimitta alpha drift upward across rounds; check that the within-person link is
    # not just that shared drift: mixed model with round as a covariate.
    import statsmodels.formula.api as smf
    m2 = rd.dropna(subset=["candle_drop", "nim_drop"]).copy()
    m2["candle_c"] = m2.candle_drop - m2.groupby("participant").candle_drop.transform("mean")
    m2["candle_m"] = m2.groupby("participant").candle_drop.transform("mean")
    fit = smf.mixedlm("nim_drop ~ candle_c + candle_m + round", m2, groups=m2["participant"]).fit(reml=True)
    ci_ = fit.conf_int().loc["candle_c"]
    a2b = dict(beta=fit.params["candle_c"], ci_low=ci_[0], ci_high=ci_[1], p=fit.pvalues["candle_c"],
               beta_round=fit.params["round"], p_round=fit.pvalues["round"], n_rounds=len(m2), n=m2.participant.nunique())
    log("\nA2/A3. Correlations (Holm within level across the three tests)")
    for _, r in rt.iterrows():
        extra = f", {int(r.n_rounds)} rounds" if pd.notna(r.get("n_rounds", np.nan)) else ""
        log(f"  {r.test:<42} {r.level:<34} r {r.r:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] p {r.p:.4f} "
            f"(Holm {r.p_holm:.4f}) n={int(r.n)}{extra}")
    log(f"  A2b within-person slope controlling for round: {a2b['beta']:+.3f} [{a2b['ci_low']:+.3f}, {a2b['ci_high']:+.3f}] "
        f"p {a2b['p']:.4f}; round {a2b['beta_round']:+.3f} p {a2b['p_round']:.4f} "
        f"({a2b['n_rounds']} rounds, {a2b['n']} participants)")
    b = K.boot_mixed(lambda x: smf.mixedlm("nim_drop ~ candle_c + candle_m + round", x, groups=x["participant"]).fit(reml=True),
                     m2, ["candle_c", "round"])
    for t in b:
        BOOT.append(dict(model="A2b gaze -> nimitta with round", term=t, **b[t]))
    a2b.update(p_boot=b["candle_c"]["p_boot"], boot_ci_low=b["candle_c"]["ci_low"], boot_ci_high=b["candle_c"]["ci_high"])
    log(f"      within-person slope, {K.fmt_boot(b['candle_c'])}; round, {K.fmt_boot(b['round'])}")
    pd.DataFrame([a2b]).round(5).to_csv(f"{OUT}/gaze_nimitta_mixed.csv", index=False)

    # A2c: is the gaze -> nimitta link in the first 60 s, after 60 s, or both?
    # Same rounds for both windows (rounds with >= 20 s after 60 s), so the comparison is like for like.
    log("\nA2c. Candle drop vs nimitta drop, split into the first 60 s and after 60 s of each round")
    both = rd.dropna(subset=["candle_drop", "nim_drop_first60", "nim_drop_after60"]).copy()
    a2c = []
    for lab, col, dat in [("first 60 s, all rounds", "nim_drop_first60", rd),
                          ("first 60 s, matched rounds", "nim_drop_first60", both),
                          ("after 60 s, matched rounds", "nim_drop_after60", both)]:
        d = dat.dropna(subset=["candle_drop", col]).copy()
        rc = rmcorr(d, "candle_drop", col)
        d["candle_c"] = d.candle_drop - d.groupby("participant").candle_drop.transform("mean")
        d["candle_m"] = d.groupby("participant").candle_drop.transform("mean")
        ft = smf.mixedlm(f"{col} ~ candle_c + candle_m + round", d, groups=d["participant"]).fit(reml=True)
        ci2 = ft.conf_int().loc["candle_c"]
        bb = K.boot_mixed(lambda x, col=col: smf.mixedlm(f"{col} ~ candle_c + candle_m + round", x,
                                                         groups=x["participant"]).fit(reml=True), d, ["candle_c"])["candle_c"]
        BOOT.append(dict(model=f"A2c {lab}", term="candle_c", **bb))
        a2c.append(dict(window=lab, r_rm=rc["r"], r_ci_low=rc["ci_low"], r_ci_high=rc["ci_high"], p_rm=rc["p"],
                        rounds_rm=rc["n_rounds"], n_rm=rc["n"], beta=ft.params["candle_c"], beta_ci_low=ci2[0],
                        beta_ci_high=ci2[1], p_beta=ft.pvalues["candle_c"], rounds=len(d), n=d.participant.nunique()))
        log(f"  {lab:<28} r_rm {rc['r']:+.2f} [{rc['ci_low']:+.2f}, {rc['ci_high']:+.2f}] p {rc['p']:.4f} "
            f"({rc['n_rounds']} rounds, {rc['n']} people) | slope with round covariate {ft.params['candle_c']:+.3f} "
            f"[{ci2[0]:+.3f}, {ci2[1]:+.3f}] p {ft.pvalues['candle_c']:.4f} ({len(d)} rounds, {d.participant.nunique()} people)")
        log(f"      slope, {K.fmt_boot(bb)}")
    # interaction: does the slope differ between windows? (matched rounds, two rows per round)
    lg = pd.concat([both.assign(window="early", drop=both.nim_drop_first60),
                    both.assign(window="late", drop=both.nim_drop_after60)], ignore_index=True)
    lg["candle_c"] = lg.candle_drop - lg.groupby("participant").candle_drop.transform("mean")
    lg["candle_m"] = lg.groupby("participant").candle_drop.transform("mean")
    lg["rid"] = lg.participant + "_" + lg["round"].astype(str)
    fi = smf.mixedlm("drop ~ candle_c * C(window, Treatment('early')) + candle_m + round", lg, groups=lg["participant"],
                     vc_formula={"rid": "0 + C(rid)"}).fit(reml=True)
    key = [k for k in fi.params.index if k.startswith("candle_c:")][0]
    ci3 = fi.conf_int().loc[key]
    a2c_int = dict(term="slope difference (after 60 s minus first 60 s)", beta=fi.params[key], ci_low=ci3[0],
                   ci_high=ci3[1], p=fi.pvalues[key], rounds=len(both), n=both.participant.nunique())
    log(f"  slope difference, after 60 s minus first 60 s: {a2c_int['beta']:+.3f} [{a2c_int['ci_low']:+.3f}, "
        f"{a2c_int['ci_high']:+.3f}] p {a2c_int['p']:.4f} ({len(both)} rounds, {both.participant.nunique()} people)")
    bi = K.boot_mixed(lambda x: smf.mixedlm("drop ~ candle_c * C(window, Treatment('early')) + candle_m + round", x,
                                            groups=x["participant"], vc_formula={"rid": "0 + C(rid)"}).fit(reml=True),
                      lg, [key])[key]
    BOOT.append(dict(model="A2c slope difference", term=key, **bi))
    a2c_int.update(p_boot=bi["p_boot"], boot_ci_low=bi["ci_low"], boot_ci_high=bi["ci_high"])
    log(f"      slope difference, {K.fmt_boot(bi)}")
    pd.DataFrame(BOOT).round(5).to_csv(f"{OUT}/mixed_bootstrap.csv", index=False)
    pd.DataFrame(a2c).round(5).to_csv(f"{OUT}/gaze_nimitta_by_window.csv", index=False)
    pd.DataFrame([a2c_int]).round(5).to_csv(f"{OUT}/gaze_nimitta_window_interaction.csv", index=False)

    # ---------- A4 33-40 Hz ----------
    hf = pd.DataFrame(hf_rows)
    hf.round(4).to_csv(f"{OUT}/hf_33_40.csv", index=False)
    w = {s: hf.pivot_table(index="participant", columns="condition", values=s) for s in ["post", "Fz", "Fp1", "eye_p2p"]}
    dd = pd.DataFrame({s: w[s]["nimitta"] - w[s]["bodyscan"] for s in w}).dropna()
    log(f"\nA4. 33-40 Hz log10 power, nimitta - body scan (n = {len(dd)})")
    a4 = []
    for s in ["post", "Fz", "Fp1"]:
        r = K.paired(w[s].loc[dd.index, "nimitta"], w[s].loc[dd.index, "bodyscan"])
        a4.append(dict(site=s, **r))
        log(f"  {s:<5} {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] d_z {r['dz']:+.2f} p {r['p_t']:.4f} "
            f"higher in {r['n_a_gt_b']}/{r['n']}")
    r = K.paired(dd["post"], dd["Fp1"])
    log(f"  posterior vs Fp1 difference: {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] p {r['p_t']:.4f}")
    cors = {}
    for x, lab in [("Fp1", "Fp1 33-40 Hz change"), ("Fz", "Fz 33-40 Hz change"), ("eye_p2p", "Fp1 eye-activity change")]:
        cors[x] = spear(dd["post"], dd[x])
        log(f"  posterior change vs {lab}: rho {cors[x]['r']:+.2f} [{cors[x]['ci_low']:+.2f}, {cors[x]['ci_high']:+.2f}] "
            f"p {cors[x]['p']:.4f}")
    pd.DataFrame(a4).round(5).to_csv(f"{OUT}/hf_33_40_contrasts.csv", index=False)
    pd.DataFrame([dict(measure=f"posterior vs {x}", **cors[x]) for x in cors]).round(5).to_csv(
        f"{OUT}/hf_33_40_correlations.csv", index=False)
    with open(f"{OUT}/aftereffect.txt", "w") as fh:
        fh.write("\n".join(LINES))

    # ---------- Figure S6 ----------
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=K.size(K.DOUBLE * 0.85, 118 * K.MM), gridspec_kw=dict(wspace=0.72, hspace=0.75))
    ax = axs.ravel()
    a = ax[0]
    sub_ok = lt.dropna(subset=["nim_early", "nim_late"])
    d_e, d_l = sub_ok.nim_early - sub_ok.ec, sub_ok.nim_late - sub_ok.ec
    for e, l in zip(d_e, d_l):
        a.plot([0, 1], [e, l], "-", color=K.MUTED, lw=0.45, alpha=0.6, zorder=1)
    for x, v in [(0, d_e), (1, d_l)]:
        a.scatter(np.full(len(v), x), v, s=8, color=K.COLOR["nimitta"], edgecolor="white", lw=0.3, zorder=2)
        m, ci = v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        a.errorbar(x + 0.2, m, yerr=ci, fmt="o", color=K.INK, ms=3.5, lw=1, capsize=0, zorder=3)
    a.axhline(0, color=K.INK, lw=0.6)
    a.set(xticks=[0, 1], xticklabels=["First\n60 s", "After\n60 s"], xlim=(-0.4, 1.5),
          ylabel="Nimitta minus EC rest\n(periodic alpha, log$_{10}$)")
    a.set_title(f"Early vs late (n = {len(sub_ok)})")
    K.panel(a, "A", x=-0.42)
    # B, C: within-person relation (person-centred), first 60 s and after 60 s, matched rounds
    lims = []
    for a, col, title, L, k in [(ax[1], "nim_drop_first60", "Gaze vs nimitta, first 60 s", "B", 1),
                                (ax[2], "nim_drop_after60", "Gaze vs nimitta, after 60 s", "C", 2)]:
        d = both[both.groupby("participant").candle_drop.transform("count") >= 2].copy()
        xc = d.candle_drop - d.groupby("participant").candle_drop.transform("mean")
        yc = d[col] - d.groupby("participant")[col].transform("mean")
        a.scatter(xc, yc, s=10, color=K.COLOR["nimitta"], edgecolor="white", lw=0.3, zorder=3)
        b = float((xc * yc).sum() / (xc ** 2).sum())
        xx = np.array([xc.min(), xc.max()])
        a.plot(xx, b * xx, color=K.INK, lw=0.9, zorder=2)
        a.axhline(0, color=K.MUTED, lw=0.5)
        a.axvline(0, color=K.MUTED, lw=0.5)
        r_ = a2c[k]
        a.text(0.03, 0.97, (f"r$_{{rm}}$ = {r_['r_rm']:+.2f} [{r_['r_ci_low']:+.2f}, {r_['r_ci_high']:+.2f}]\n"
                            f"{K.fmt_p(r_['p_rm'])}, {int(r_['rounds_rm'])} rounds").replace("-", "−"),
               transform=a.transAxes, fontsize=K.fs(5.6), va="top", ha="left")
        a.set(xlabel="Gaze drop, centred within person\n(candle minus EO rest, log$_{10}$)",
              ylabel="Nimitta drop, centred within person\n(nimitta minus EC rest, log$_{10}$)")
        a.set_title(title)
        K.panel(a, L, x=-0.52)
        lims.append((a.get_xlim(), a.get_ylim()))
    lo_x = min(l[0][0] for l in lims); hi_x = max(l[0][1] for l in lims)
    lo_y = min(l[1][0] for l in lims); hi_y = max(l[1][1] for l in lims) + 0.06
    for a in (ax[1], ax[2]):
        a.set(xlim=(lo_x, hi_x), ylim=(lo_y, hi_y))
    for a, x, y, xl, title, L, i in [
            (ax[3], "nimitta_s", "nim_drop_first60", "Mean nimitta duration (s)", "Duration vs early suppression", "D", 4)]:
        d = pm[[x, y]].dropna()
        a.scatter(d[x], d[y], s=12, color=K.INK, edgecolor="white", lw=0.4, zorder=3)
        a.axhline(0, color=K.MUTED, lw=0.5)
        b_, w_ = rt.iloc[i], rt.iloc[i + 1]
        txt = (f"between: $\\rho$ = {b_.r:+.2f}, {K.fmt_p(b_.p)}, n = {int(b_.n)}\n"
               f"within: r$_{{rm}}$ = {w_.r:+.2f}, {K.fmt_p(w_.p)}").replace("-", "−")
        a.set_ylim(top=0.32)
        a.text(0.03, 0.97, txt, transform=a.transAxes, fontsize=K.fs(5.6), va="top", ha="left")
        a.set(xlabel=xl, ylabel="Nimitta minus EC rest\n(periodic alpha, log$_{10}$)" if i == 0 else
              "Nimitta minus EC rest, first 60 s\n(periodic alpha, log$_{10}$)")
        a.set_title(title)
        K.panel(a, L, x=-0.52)
    K.save(fig, OUT, "figS5_aftereffect")

    # ---------- Figure S7 ----------
    fig, ax = plt.subplots(1, 2, figsize=K.size(K.DOUBLE * 0.8, 58 * K.MM), gridspec_kw=dict(wspace=0.5))
    a = ax[0]
    sites = ["post", "Fz", "Fp1"]
    for _, row in dd.iterrows():
        a.plot(range(3), [row[s] for s in sites], "-", color=K.MUTED, lw=0.45, alpha=0.6, zorder=1)
    for i, s in enumerate(sites):
        v = dd[s]
        a.scatter(np.full(len(v), i), v, s=8, color=K.INK2, edgecolor="white", lw=0.3, zorder=2)
        m, ci = v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        a.errorbar(i + 0.2, m, yerr=ci, fmt="o", color=K.INK, ms=3.5, lw=1, capsize=0, zorder=3)
    a.axhline(0, color=K.INK, lw=0.6)
    a.set(xticks=range(3), xticklabels=["Posterior", "Fz", "Fp1"], xlim=(-0.4, 2.5),
          ylabel="Nimitta minus body scan\n33$-$40 Hz power (log$_{10}$)")
    a.set_title(f"33$-$40 Hz by site (n = {len(dd)})")
    K.panel(a, "A", x=-0.35)
    a = ax[1]
    a.scatter(dd["Fp1"], dd["post"], s=12, color=K.INK, edgecolor="white", lw=0.4, zorder=3)
    a.axhline(0, color=K.MUTED, lw=0.5)
    a.axvline(0, color=K.MUTED, lw=0.5)
    c = cors["Fp1"]
    a.set_ylim(top=0.85)
    a.text(0.03, 0.97, f"$\\rho$ = {c['r']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]\n{K.fmt_p(c['p'])}".replace("-", "−"),
           transform=a.transAxes, fontsize=K.fs(5.8), va="top", ha="left")
    a.set(xlabel="Fp1 change, 33$-$40 Hz (log$_{10}$)", ylabel="Posterior change, 33$-$40 Hz (log$_{10}$)")
    a.set_title("Posterior vs frontal change")
    K.panel(a, "B", x=-0.35)
    K.save(fig, OUT, "figS8_hf_33_40")


if __name__ == "__main__":
    main()
