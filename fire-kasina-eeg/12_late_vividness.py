#!/usr/bin/env python3
"""
12_late_vividness.py - EXPLORATORY (post hoc): do the ratings track alpha better once the early dip is gone?

Rationale: the first ~90 s of each nimitta may be dominated by an after-effect of looking at a bright
light, which could mask a relation between the experience and alpha. Here the vividness analyses are
repeated with nimitta alpha from after each participant's leave-one-out cutoff (95 % of the early dip
gone; from 11_timecourse_cutoff.py), and compared with whole-round alpha in the SAME rounds.

V1  within people (H2 model): alpha ~ rating_within + rating_between + (1 | participant), ratings
    person-mean centred, round-level periodic alpha (FOOOF on the mean spectrum of that round's epochs
    after the cutoff; >= 5 epochs). Vividness (main), attention and stability.
V2  between people: Spearman of mean vividness with late nimitta alpha minus eyes-closed rest, and with
    the late nimitta alpha level.
Excluded: sub18 (no nimitta), sub09 (no vividness ratings).
Outputs  results/9_late_vividness/: late_rounds.csv, late_vividness_within.csv, late_vividness_between.csv,
         late_vividness.txt, figS9_late_vividness.pdf/.png
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import kasina_common as K

sys.path.insert(0, K.CODE)
TC = importlib.import_module("11_timecourse_cutoff")

OUT = K.outdir("9_late_vividness")
CUTOFFS = os.path.join(K.ROOT, "results", "8_timecourse_cutoff", "loo_cutoffs.csv")
RATINGS = [("rating_vividness_1_10", "vividness"), ("rating_attention_1_10", "attention"),
           ("rating_stability_1_10", "stability")]
LINES = []


def log(s=""):
    print(s)
    LINES.append(s)


def h2(d, ycol, rcol):
    d = d.dropna(subset=[ycol, rcol]).copy()
    d["between"] = d.groupby("participant")[rcol].transform("mean")
    d["within"] = d[rcol] - d["between"]
    d["between"] -= d["between"].mean()
    m = smf.mixedlm(f"{ycol} ~ within + between", d, groups=d["participant"]).fit(reml=True)
    ci = m.conf_int().loc["within"]
    b = K.boot_mixed(lambda x: smf.mixedlm(f"{ycol} ~ within + between", x, groups=x["participant"]).fit(reml=True),
                     d, ["within"])["within"]
    return dict(slope=m.params["within"], ci_low=ci[0], ci_high=ci[1], p=m.pvalues["within"],
                p_boot=b["p_boot"], boot_ci_low=b["ci_low"], boot_ci_high=b["ci_high"],
                rounds=len(d), n=d.participant.nunique(),
                n_varied=int((d.groupby("participant")[rcol].nunique() > 1).sum()))


def main():
    K.setup_style()
    sg = K.load("all_segments.csv")
    ep = K.load("all_epochs.csv")
    cd = K.load("all_conditions.csv")
    wide = cd.pivot_table(index="participant", columns="condition", values=K.PRIMARY)
    iaf = ep.groupby("participant")["iaf_hz"].first()
    cut = pd.read_csv(CUTOFFS).set_index("participant")["cutoff"]

    nim = sg[(sg.condition == "nimitta") & ~sg.exclude.astype(str).str.lower().eq("true")
             & ~sg.participant.isin(K.NO_VIVIDNESS + TC.NO_NIMITTA)].copy()
    rows, specs = [], {}
    for sub in sorted(nim.participant.unique()):
        if sub not in cut.index:
            continue
        spec = specs[sub] = TC.LateSpectra(sub)
        for _, r in nim[nim.participant == sub].iterrows():
            v, n = spec.periodic_after(cut[sub], iaf[sub], rnd=r["round"])
            rows.append(dict(participant=sub, round=r["round"], cutoff_s=cut[sub], n_epochs_after=n,
                             alpha_late=v, alpha_whole=r[K.PRIMARY],
                             **{lab: r[col] for col, lab in RATINGS}))
    rd = pd.DataFrame(rows)
    rd["ec"] = rd.participant.map(wide["rest_closed"])
    rd.round(4).to_csv(f"{OUT}/late_rounds.csv", index=False)
    late = rd.dropna(subset=["alpha_late"])
    log(f"Rounds with >= {TC.MIN_LATE_EPOCHS} epochs after the cutoff: {len(late)} of {len(rd)} "
        f"({late.participant.nunique()} participants; cutoffs {cut.min():.0f}-{cut.max():.0f} s)")

    # ---------- V1 within people ----------
    log("\nV1. Within-person rating vs periodic alpha (H2 model), late window vs whole round in the same rounds")
    w = []
    for _, lab in RATINGS:
        for ycol, win in [("alpha_late", "after cutoff"), ("alpha_whole", "whole round, same rounds")]:
            r = h2(late, ycol, lab)
            w.append(dict(rating=lab, window=win, **r))
            log(f"  {lab:<10} {win:<26} slope {r['slope']:+.3f} per point [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
                f"p {r['p']:.3f}; {r['rounds']} rounds, {r['n']} people, {r['n_varied']} varied their rating; "
                f"bootstrap [{r['boot_ci_low']:+.3f}, {r['boot_ci_high']:+.3f}] p {r['p_boot']:.3f}")
    r = h2(rd, "alpha_whole", "vividness")
    w.append(dict(rating="vividness", window="whole round, all rounds", **r))
    log(f"  vividness  whole round, all rounds       slope {r['slope']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
        f"p {r['p']:.3f}; {r['rounds']} rounds, {r['n']} people")
    w = pd.DataFrame(w)
    w.round(5).to_csv(f"{OUT}/late_vividness_within.csv", index=False)

    # ---------- V2 between people ----------
    log("\nV2. Between-person mean vividness vs late nimitta alpha (Spearman, bootstrap 95% CI)")
    pm = late.groupby("participant").agg(vividness=("vividness", "mean"), late=("alpha_late", "mean"),
                                         whole=("alpha_whole", "mean"), ec=("ec", "first"))
    # person-level late alpha from all late epochs pooled (not the mean of rounds), as for the primary outcome
    pooled = {}
    for sub in pm.index:
        v, _ = specs[sub].periodic_after(cut[sub], iaf[sub])
        pooled[sub] = v
    pm["late_pooled"] = pd.Series(pooled)
    b = []
    for ycol, lab in [("late_pooled", "late nimitta minus EC rest"), ("late_level", "late nimitta level"),
                      ("whole", "whole-round nimitta minus EC rest (same people)")]:
        y = pm.late_pooled - pm.ec if ycol == "late_pooled" else (pm.late_pooled if ycol == "late_level" else pm.whole - pm.ec)
        d = pd.concat([pm.vividness, y], axis=1).dropna()
        rho, lo, hi = K.bootstrap_spearman(d.iloc[:, 0], d.iloc[:, 1])
        p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[1]
        b.append(dict(outcome=lab, rho=rho, ci_low=lo, ci_high=hi, p=p, n=len(d)))
        log(f"  vividness vs {lab:<48} rho {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] p {p:.3f} n={len(d)}")
    b = pd.DataFrame(b)
    b.round(5).to_csv(f"{OUT}/late_vividness_between.csv", index=False)
    with open(f"{OUT}/late_vividness.txt", "w") as fh:
        fh.write("\n".join(LINES))

    # ---------- Figure S9 ----------
    import matplotlib.pyplot as plt
    fig, (a, c) = plt.subplots(1, 2, figsize=K.size(K.DOUBLE * 0.85, 62 * K.MM), gridspec_kw=dict(wspace=0.5))
    d = late.copy()
    d = d[d.groupby("participant").vividness.transform("count") >= 2]
    xc = d.vividness - d.groupby("participant").vividness.transform("mean")
    yc = d.alpha_late - d.groupby("participant").alpha_late.transform("mean")
    rng = np.random.default_rng(5)
    a.scatter(xc + rng.uniform(-0.06, 0.06, len(xc)), yc, s=10, color=K.COLOR["nimitta"], edgecolor="white", lw=0.3, zorder=3)
    r0 = w[(w.rating == "vividness") & (w.window == "after cutoff")].iloc[0]
    xx = np.array([xc.min(), xc.max()])
    a.plot(xx, r0.slope * xx, color=K.INK, lw=0.9)
    a.axhline(0, color=K.MUTED, lw=0.5)
    a.axvline(0, color=K.MUTED, lw=0.5)
    a.text(0.03, 0.97, (f"slope {r0.slope:+.3f} per point\n[{r0.ci_low:+.3f}, {r0.ci_high:+.3f}], {K.fmt_p(r0.p)}\n"
                        f"{int(r0.rounds)} rounds, {int(r0.n)} people").replace("-", "−"),
           transform=a.transAxes, fontsize=K.fs(5.6), va="top")
    a.set(xlabel="Vividness, centred within person", ylabel="Late nimitta alpha, centred within person\n(periodic, log$_{10}$)")
    a.set_ylim(top=a.get_ylim()[1] + 0.12 * np.ptp(a.get_ylim()))
    a.set_title("Within people, after the early dip")
    K.panel(a, "A", x=-0.36)
    q = pd.concat([pm.vividness, (pm.late_pooled - pm.ec).rename("y")], axis=1).dropna()
    c.scatter(q.vividness, q.y, s=12, color=K.INK, edgecolor="white", lw=0.4, zorder=3)
    c.axhline(0, color=K.MUTED, lw=0.5)
    b0 = b.iloc[0]
    c.text(0.03, 0.97, f"$\\rho$ = {b0.rho:+.2f} [{b0.ci_low:+.2f}, {b0.ci_high:+.2f}]\n{K.fmt_p(b0.p)}, n = {int(b0.n)}".replace("-", "−"),
           transform=c.transAxes, fontsize=K.fs(5.6), va="top")
    c.set_ylim(top=c.get_ylim()[1] + 0.12 * np.ptp(c.get_ylim()))
    c.set(xlabel="Mean vividness rating (1$-$10)", ylabel="Late nimitta minus EC rest\n(periodic alpha, log$_{10}$)")
    c.set_title("Between people, after the early dip")
    K.panel(c, "B", x=-0.36)
    K.save(fig, OUT, "figS7_late_vividness")


if __name__ == "__main__":
    main()
