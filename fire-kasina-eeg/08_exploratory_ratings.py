#!/usr/bin/env python3
"""
08_exploratory_ratings.py - EXPLORATORY (post hoc): relations between self-report measures.

Added after data collection, out of curiosity; no EEG involved.
  R1  vividness vs stability of the nimitta
        between people: Spearman on each person's mean rating across rounds
        within people:  repeated-measures correlation (rmcorr; Bakdash & Marusich, 2017) across rounds
  R2  hours slept the previous night vs sleepiness at check-in (KSS), between people
  R3  sleepiness after the kasina (KSS) vs mean nimitta vividness, between people
      (also reported: check-in KSS vs mean vividness)
  R4  does sleepiness explain why vivid raters have low alpha? (added in revision, sensitivity analysis)
        (a) periodic posterior alpha in eyes-closed rest vs sleepiness and sleep, between people (n = 19):
            KSS at check-in, KSS after eyes-closed rest, mean KSS over all blocks, hours slept
        (b) mean vividness vs alpha, Spearman partial correlation controlling each sleepiness measure
            (pingouin.partial_corr; 95% CI from Fisher's z), for eyes-closed rest alpha, and for alpha in each
            condition controlling the KSS rated after that block. Not Holm-corrected: these re-test an existing
            result with a covariate.
Spearman because the ratings are ordinal 1-10 / 1-9 scales with many ties and n <= 19.
95% CIs by bootstrap (5,000 resamples of participants). Holm across R1 (between), R2, R3.
Excluded: sub09 (rated absorption, not vividness/stability), sub18 (never saw a nimitta).
Outputs  results/5_exploratory/: rating_correlations.csv, vividness_alpha_sleepiness.csv,
         figS4_rating_correlations.pdf/.png/.tif
"""
import glob
import os

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

import kasina_common as K

OUT = K.outdir("5_exploratory")
NO_NIMITTA = ["sub18"]


def checkin():
    rows = []
    for f in sorted(glob.glob(os.path.join(K.ROOT, "sub*", "checkin.csv"))):
        c = pd.read_csv(f).iloc[0]
        rows.append({"participant": c["code"], "hours_slept": float(c["hours_slept"]), "kss_checkin_file": float(c["kss_1_9"])})
    return pd.DataFrame(rows).set_index("participant")


def main():
    K.setup_style()
    sg = K.load("all_segments.csv")
    rounds = sg[(sg.condition == "nimitta") & ~sg.participant.isin(K.NO_VIVIDNESS + NO_NIMITTA)]
    rounds = rounds.dropna(subset=["rating_vividness_1_10", "rating_stability_1_10"])
    person = rounds.groupby("participant")[["rating_vividness_1_10", "rating_stability_1_10"]].mean()
    person.columns = ["vividness", "stability"]
    kss_kasina = (sg[sg.condition == "nimitta"].groupby("participant")["kss_after_block"].first())
    ci = checkin()
    person = person.join(kss_kasina.rename("kss_after_kasina")).join(ci)

    res = []

    def add(label, level, x, y):
        d = pd.concat([x, y], axis=1).dropna()
        rho, lo, hi = K.bootstrap_spearman(d.iloc[:, 0], d.iloc[:, 1])
        p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[1]
        res.append(dict(test=label, level=level, method="Spearman", n=len(d), r=rho, ci_low=lo, ci_high=hi, p=p))

    add("R1 vividness vs stability", "between people (person means)", person.vividness, person.stability)
    rc = K.rmcorr(rounds, "rating_vividness_1_10", "rating_stability_1_10")
    r, lo, hi, p, n, k, dof = rc["r"], rc["ci_low"], rc["ci_high"], rc["p"], rc["n_rounds"], rc["n"], rc["dof"]
    res.append(dict(test="R1 vividness vs stability", level=f"within people (rmcorr, {n} rounds, df = {dof})",
                    method="rmcorr", n=k, r=r, ci_low=lo, ci_high=hi, p=p))
    add("R2 hours slept vs KSS at check-in", "between people", ci.hours_slept, ci.kss_checkin_file)
    add("R3 KSS after kasina vs vividness", "between people", person.kss_after_kasina, person.vividness)
    add("R3b KSS at check-in vs vividness", "between people", person.kss_checkin_file, person.vividness)

    t = pd.DataFrame(res)
    fam = t.index[(t.level.str.startswith("between")) & t.test.str.match(r"R[123] ")]
    t["p_holm"] = np.nan
    t.loc[fam, "p_holm"] = K.holm(t.loc[fam, "p"].to_numpy())
    t.round(4).to_csv(f"{OUT}/rating_correlations.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    # within-person variation in the ratings
    sd = rounds.groupby("participant")[["rating_vividness_1_10", "rating_stability_1_10"]].std().mean()
    nvar = (rounds.groupby("participant")[["rating_vividness_1_10", "rating_stability_1_10"]].nunique() > 1).sum()
    print("mean within-person SD:", sd.round(2).to_dict(), "| participants who varied:", nvar.to_dict(),
          "| rounds:", len(rounds), "participants:", rounds.participant.nunique())

    # ---- R4: sleepiness and the vividness-alpha relation ----
    cond = K.load("all_conditions.csv")
    alpha = cond.pivot(index="participant", columns="condition", values=K.PRIMARY)
    kss = cond.pivot(index="participant", columns="condition", values="kss_after_block")
    blocks = ["rest_closed", "rest_open", "bodyscan", "nimitta"]
    sl = pd.DataFrame({"kss_checkin": ci.kss_checkin_file, "kss_after_ec": kss["rest_closed"],
                       "kss_mean": kss[blocks].mean(axis=1), "hours_slept": ci.hours_slept})
    names = {"kss_checkin": "sleepiness at check-in (KSS)", "kss_after_ec": "sleepiness after eyes-closed rest (KSS)",
             "kss_mean": "mean sleepiness over the session (KSS)", "hours_slept": "hours slept the previous night"}
    r4 = []
    for v in sl.columns:                                   # (a) alpha vs sleepiness, all participants
        d = pd.concat([alpha["rest_closed"], sl[v]], axis=1).dropna()
        rho, lo, hi = K.bootstrap_spearman(d.iloc[:, 0], d.iloc[:, 1])
        r4.append(dict(test="R4a eyes-closed rest alpha vs " + names[v], covariate="", n=len(d), r=rho,
                       ci_low=lo, ci_high=hi, p=stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[1], ci_method="bootstrap"))
    pv = person[["vividness"]].join(alpha["rest_closed"].rename("alpha")).join(sl).dropna()
    c0 = pg.corr(pv.vividness, pv.alpha, method="spearman").iloc[0]
    r4.append(dict(test="R4b mean vividness vs eyes-closed rest alpha", covariate="none", n=len(pv), r=c0["r"],
                   ci_low=c0["CI95"][0] if "CI95" in c0 else c0["CI95%"][0],
                   ci_high=c0["CI95"][1] if "CI95" in c0 else c0["CI95%"][1], p=c0["p_val"] if "p_val" in c0 else c0["p-val"],
                   ci_method="Fisher z"))
    def partial(df, x, y, cov):
        pc = pg.partial_corr(df, x=x, y=y, covar=cov, method="spearman").iloc[0]
        ci95 = pc["CI95"] if "CI95" in pc else pc["CI95%"]
        return pc["r"], ci95[0], ci95[1], (pc["p_val"] if "p_val" in pc else pc["p-val"])
    for v in sl.columns:                                   # (b) partial correlations, eyes-closed rest
        r, lo, hi, p = partial(pv, "vividness", "alpha", v)
        r4.append(dict(test="R4b mean vividness vs eyes-closed rest alpha", covariate=names[v], n=len(pv), r=r,
                       ci_low=lo, ci_high=hi, p=p, ci_method="Fisher z"))
    kss_for = {"rest_closed": "rest_closed", "rest_open": "rest_open", "bodyscan": "bodyscan",
               "candle": "nimitta", "nimitta": "nimitta"}   # sleepiness was rated once after the kasina
    for c_, k_ in kss_for.items():                         # (b) each condition with its own block's KSS
        d = person[["vividness"]].join(alpha[c_].rename("alpha")).join(kss[k_].rename("kss")).dropna()
        r, lo, hi, p = partial(d, "vividness", "alpha", "kss")
        r4.append(dict(test=f"R4b mean vividness vs {c_} alpha", covariate="sleepiness after that block (KSS)",
                       n=len(d), r=r, ci_low=lo, ci_high=hi, p=p, ci_method="Fisher z"))
    t4 = pd.DataFrame(r4)
    t4.round(4).to_csv(f"{OUT}/vividness_alpha_sleepiness.csv", index=False)
    print("\nR4 sleepiness and the vividness-alpha relation")
    print(t4.round(3).to_string(index=False))

    # ---- Figure S4 ----
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(2, 2, figsize=K.size(K.DOUBLE * 0.78, 118 * K.MM))
    axes = axs.ravel()
    spec = [
        (axes[0], person.vividness, person.stability, "Mean vividness (1$-$10)", "Mean stability (1$-$10)", 0, "A", 0.0),
        (axes[1], ci.hours_slept, ci.kss_checkin_file, "Hours slept previous night", "Sleepiness at check-in (KSS 1$-$9)", 2, "B", 0.12),
        (axes[2], person.vividness, person.kss_after_kasina, "Mean vividness (1$-$10)", "Sleepiness after kasina (KSS 1$-$9)", 3, "C", 0.12),
    ]
    for ax, x, y, xl, yl, i, letter, jit in spec:
        d = pd.concat([x, y], axis=1).dropna()
        xv, yv = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
        ax.scatter(xv + rng.uniform(-jit, jit, len(xv)), yv + rng.uniform(-jit, jit, len(yv)),
                   s=14, color=K.INK, edgecolor="white", linewidth=0.4, zorder=3)
        row = t.iloc[i]
        txt = (f"$\\rho$ = {row.r:+.2f} [{row.ci_low:+.2f}, {row.ci_high:+.2f}]\n"
               f"{K.fmt_p(row.p)}, Holm {K.fmt_p(row.p_holm)}, n = {int(row.n)}").replace("-", "−")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=K.fs(5.8))
        ax.set(xlabel=xl, ylabel=yl)
        K.panel(ax, letter, x=-0.28)
    w = t.iloc[1]
    axes[0].text(0.03, 0.80, f"within people: r$_{{rm}}$ = {w.r:+.2f}, {K.fmt_p(w.p)}".replace("-", "\u2212"),
                 transform=axes[0].transAxes, ha="left", va="top", fontsize=K.fs(5.8), color=K.INK2)
    axes[0].set(xlim=(1, 10.5), ylim=(0.5, 14.5), yticks=range(2, 11, 2))
    axes[1].set(xlim=(3.5, 9.5), ylim=(0.5, 9.5), yticks=range(1, 10))
    axes[2].set(xlim=(1, 10.5), ylim=(0.5, 10.5), yticks=range(1, 10))
    axes[0].set_title("Vividness and stability")
    axes[1].set_title("Sleep and sleepiness")
    axes[2].set_title("Sleepiness and vividness")
    # panel D: vividness-alpha correlation with and without sleepiness covariates
    ax = axes[3]
    dd = t4[t4.test == "R4b mean vividness vs eyes-closed rest alpha"].reset_index(drop=True)
    labels = ["unadjusted", "KSS at check-in", "KSS after EC rest", "mean KSS", "hours slept"]
    ys = np.arange(len(dd))[::-1]
    ax.axvline(0, color=K.INK2, lw=0.6)
    ax.errorbar(dd.r, ys, xerr=[dd.r - dd.ci_low, dd.ci_high - dd.r], fmt="o", color=K.INK, ms=4,
                capsize=2, lw=0.9, mfc=K.INK)
    ax.set(yticks=ys, yticklabels=labels, xlim=(-1, 0.5), xticks=[-1, -0.5, 0], xlabel="Spearman $\\rho$, vividness vs\nEC rest alpha (partial)")
    for y, (_, row) in zip(ys, dd.iterrows()):
        ax.text(0.48, y, K.fmt_p(row.p).replace("-", "\u2212"), ha="right", va="center", fontsize=K.fs(5.8))
    ax.set_title("Adjusted for sleepiness")
    K.panel(axes[3], "D", x=-0.62)
    fig.subplots_adjust(wspace=0.75, hspace=0.75, left=0.12, right=0.97)
    K.save(fig, OUT, "figS4_rating_correlations")


if __name__ == "__main__":
    main()
