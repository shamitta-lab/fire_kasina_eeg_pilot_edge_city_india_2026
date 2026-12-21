#!/usr/bin/env python3
"""
04_secondary_prespecified.py - SECONDARY analyses prespecified in the Substack post (18 Oct 2026).

H2  "Across cycles within a participant, higher nimitta vividness ratings go with lower
     posterior alpha."  -> mixed model on nimitta rounds:
     alpha ~ vividness_within + vividness_between + (1 | participant)   (person-mean centred)
     (attention and stability ratings reported alongside; not prespecified). Excludes sub09.
R   "... and recovers when it fades"  -> time course within each nimitta round.
     Per kept 4-s epoch: periodic alpha (post region, IAF +-2 Hz, FOOOF per epoch) minus the
     person's eyes-closed-rest value; time = fraction of that round's nimitta (0 = eyes closed,
     1 = reported fade), fifths. Mixed model alpha ~ fraction + (1 | participant) + (1 | round).
     Welch band power version alongside (per-epoch FOOOF is noisy). Also seconds since eye
     closure in long rounds (>= 150 s). Excludes sub22 (fade not signalled).
Outputs results/2_secondary_prespecified/: secondary_prespecified.txt, timecourse_fifths.csv,
        fig2_vividness_timecourse.pdf/.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import kasina_common as K

OUT = K.outdir("2_secondary_prespecified")
LINES = []
N_BINS = 5
WELCH = "post_alpha_log10_iaf"


BOOT = []
FADE = []


def log(s=""):
    print(s)
    LINES.append(s)


def main():
    K.setup_style()
    cd, sg, ep = K.load("all_conditions.csv"), K.load("all_segments.csv"), K.load("all_epochs.csv")
    nim = sg[(sg.condition == "nimitta") & ~sg.participant.isin(K.NO_VIVIDNESS)].dropna(subset=[K.PRIMARY]).copy()

    # ---- H2 ----
    log("H2. Within-person vividness and periodic alpha across nimitta rounds")
    h2, h2boot = {}, {}
    for rcol, tag in [("rating_vividness_1_10", "prespecified"), ("rating_attention_1_10", "not prespecified"),
                      ("rating_stability_1_10", "not prespecified")]:
        d = nim.dropna(subset=[rcol]).copy()
        d["between"] = d.groupby("participant")[rcol].transform("mean")
        d["within"] = d[rcol] - d["between"]
        d["between"] -= d["between"].mean()
        m = smf.mixedlm(f"{K.PRIMARY} ~ within + between", d, groups=d["participant"]).fit(reml=True)
        ci = m.conf_int().loc["within"]
        n_var = int((d.groupby("participant")[rcol].nunique() > 1).sum())
        log(f"  {rcol:<24} ({tag}) within-person slope {m.params['within']:+.3f} per point "
            f"[{ci[0]:+.3f}, {ci[1]:+.3f}], p = {m.pvalues['within']:.3f}; between-person {m.params['between']:+.3f} "
            f"(p = {m.pvalues['between']:.3f}); {len(d)} rounds, {d.participant.nunique()} people, "
            f"{n_var} with any change in rating across rounds; within-person SD {d['within'].std():.2f}")
        h2[rcol] = (d, m)
        b = K.boot_mixed(lambda x: smf.mixedlm(f"{K.PRIMARY} ~ within + between", x, groups=x["participant"]).fit(reml=True),
                         d, ["within"])["within"]
        BOOT.append(dict(model=f"H2 {rcol}", term="within", **b))
        h2boot[rcol] = b
        log(f"      within-person slope, {K.fmt_boot(b)}")

    # ---- recovery / time course ----
    log("\nR. Time course within nimitta rounds (relative to eyes-closed rest)")
    ec = cd[cd.condition == "rest_closed"].set_index("participant")
    eo = cd[cd.condition == "rest_open"].set_index("participant")
    bs = cd[cd.condition == "bodyscan"].set_index("participant")
    e = ep[(ep.condition == "nimitta") & ~ep.participant.isin(K.NO_FADE_TIME)].dropna(subset=["nimitta_s"]).copy()
    e["t_mid"] = e["t_in_segment_s"] + 2.0
    e["frac"] = (e["t_mid"] / e["nimitta_s"]).clip(0, 1)
    e["bin"] = np.minimum((e["frac"] * N_BINS).astype(int), N_BINS - 1)
    e["pr"] = e["participant"] + "_" + e["round"].astype(int).astype(str)
    for col in (K.PRIMARY, WELCH):
        e[f"{col}_rel"] = e[col] - e["participant"].map(ec[col])
    refs = {col: {"EO rest": (eo[col] - ec[col]).mean(), "Body scan": (bs[col] - ec[col]).mean()}
            for col in (K.PRIMARY, WELCH)}
    fifths = []
    for col, lab in [(K.PRIMARY, "periodic alpha (FOOOF, per epoch)"), (WELCH, "band power (Welch)")]:
        y = f"{col}_rel"
        d = e.dropna(subset=[y])
        m = smf.mixedlm(f"{y} ~ frac", d, groups=d["participant"], vc_formula={"round": "0 + C(pr)"}).fit(reml=True)
        ci = m.conf_int().loc["frac"]
        per = d.groupby(["participant", "bin"])[y].mean().unstack()
        fl = per[[0, N_BINS - 1]].dropna()
        r = K.paired(fl[N_BINS - 1], fl[0])
        b = K.boot_mixed(lambda x, y=y: smf.mixedlm(f"{y} ~ frac", x, groups=x["participant"],
                                                     vc_formula={"round": "0 + C(pr)"}).fit(reml=True), d, ["frac"])["frac"]
        BOOT.append(dict(model=f"time course {lab}", term="frac", **b))
        log(f"  {lab}: slope over the nimitta (0 -> fade) {m.params['frac']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], "
            f"p = {m.pvalues['frac']:.4f} ({len(d)} epochs, {d.participant.nunique()} people); last vs first fifth "
            f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], p = {r['p_t']:.3f}")
        log(f"     slope, {K.fmt_boot(b)}")
        summ = per.agg(["mean", "sem", "count"]).T.reset_index()
        summ["measure"] = col
        fifths.append(summ)
        for b in range(N_BINS):
            log(f"     fifth {b + 1}: {per[b].mean():+.3f} +- {per[b].sem():.3f}")
        log(f"     reference levels: EO rest {refs[col]['EO rest']:+.3f}, body scan {refs[col]['Body scan']:+.3f} (EC rest = 0)")
        # just before the fade vs earlier (rounds >= 90 s)
        dd = d[d.nimitta_s >= 90].copy()
        dd["to_fade"] = dd["nimitta_s"] - dd["t_mid"]
        a = dd[dd.to_fade <= 30].groupby("participant")[y].mean()
        b = dd[(dd.to_fade > 30) & (dd.to_fade <= 90)].groupby("participant")[y].mean()
        j = pd.concat([a, b], axis=1, keys=["last30", "before"]).dropna()
        r = K.paired(j["last30"], j["before"])
        FADE.append(dict(measure=col, **r))
        log(f"     last 30 s before fade vs 30-90 s before: {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], "
            f"p = {r['p_t']:.3f}, n = {r['n']}")
    pd.concat(fifths).to_csv(f"{OUT}/timecourse_fifths.csv", index=False)

    # seconds since eye closure, long rounds
    long = e[e.nimitta_s >= 150].copy()
    edges = [0, 15, 30, 45, 60, 90, 120, 150]
    long["tb"] = pd.cut(long["t_mid"], edges)
    abs_per = long.groupby(["participant", "tb"], observed=True)[f"{WELCH}_rel"].mean().unstack()
    log(f"  long rounds (>= 150 s): {long.groupby(['participant', 'round']).ngroups} rounds from "
        f"{long.participant.nunique()} people")

    # ---- Figure 2 ----
    fig, ax = plt.subplots(1, 3, figsize=K.size(K.DOUBLE, 60 * K.MM), gridspec_kw=dict(wspace=1.0))
    a = ax[0]
    d, m = h2["rating_vividness_1_10"]
    bv = h2boot["rating_vividness_1_10"]
    d = d.copy()
    d["y_within"] = d[K.PRIMARY] - d.groupby("participant")[K.PRIMARY].transform("mean")
    rng = np.random.default_rng(1)
    a.axhline(0, color=K.GRID, lw=0.6, zorder=0)
    a.axvline(0, color=K.GRID, lw=0.6, zorder=0)
    a.scatter(d["within"] + rng.uniform(-0.05, 0.05, len(d)), d["y_within"], s=9, color=K.COLOR["nimitta"],
              edgecolor="white", lw=0.3, zorder=2)
    xs = np.linspace(d["within"].min(), d["within"].max(), 20)
    a.plot(xs, m.params["within"] * xs, color=K.INK, lw=1)
    ci = m.conf_int().loc["within"]
    a.set(xlabel="Vividness rating\n(deviation from own mean)", ylabel="Periodic alpha\n(deviation from own mean)")
    a.set_title("Vividness (H2)")
    a.set_ylim(top=d["y_within"].max() + 0.16)
    a.text(0.03, 0.98, f"slope {m.params['within']:+.3f} per point\nbootstrap 95% CI [{bv['ci_low']:+.3f}, {bv['ci_high']:+.3f}]\n"
           f"{K.fmt_p(bv['p_boot'])}".replace("-", "−"), transform=a.transAxes, ha="left",
           va="top", fontsize=K.fs(6), color=K.INK2)
    K.panel(a, "A", x=-0.42)

    for a, col, lab, letter in [(ax[1], K.PRIMARY, "Periodic alpha (FOOOF)", "B"), (ax[2], WELCH, "Band power (Welch)", "C")]:
        per = e.dropna(subset=[f"{col}_rel"]).groupby(["participant", "bin"])[f"{col}_rel"].mean().unstack()
        x = (np.arange(N_BINS) + 0.5) / N_BINS
        mu, se = per.mean().values, per.sem().values
        a.axhline(0, color=K.INK, lw=0.8, ls=K.LSTYLE["rest_closed"])
        a.axhline(refs[col]["EO rest"], color=K.INK, lw=0.8, ls=K.LSTYLE["rest_open"])
        a.axhline(refs[col]["Body scan"], color=K.COLOR["bodyscan"], lw=0.8)
        for yv, txt, c in [(0, "EC rest", K.INK), (refs[col]["EO rest"], "EO rest", K.INK),
                           (refs[col]["Body scan"], "Body scan", K.COLOR["bodyscan"])]:
            a.text(1.02, yv, txt, transform=a.get_yaxis_transform(), fontsize=K.fs(6), va="center", color=c)
        a.fill_between(x, mu - se, mu + se, color=K.COLOR["nimitta"], alpha=0.2, lw=0)
        a.plot(x, mu, "-o", color=K.COLOR["nimitta"], ms=3, lw=1.1)
        a.set(xlim=(0, 1), xticks=[0, 0.5, 1], xticklabels=["eyes\nclosed", "", "reported\nfade"],
              ylabel=f"{lab}\nrelative to EC rest (log$_{{10}}$)")
        a.set_title(f"Across each nimitta: {lab.split(' (')[0].lower()}" if letter == "B" else lab)
        a.set_title("Course of each nimitta" if letter == "B" else "Same, band power")
        K.panel(a, letter, x=-0.42)
    K.save(fig, OUT, "fig3_vividness_timecourse")

    # supplementary: seconds since eye closure, long rounds
    fig, a = plt.subplots(figsize=K.size(K.SINGLE, 55 * K.MM))
    mids = [(l.left + l.right) / 2 for l in abs_per.columns]
    a.axhline(0, color=K.INK, lw=0.8)
    a.axhline(refs[WELCH]["EO rest"], color=K.INK, lw=0.8, ls=K.LSTYLE["rest_open"])
    a.fill_between(mids, abs_per.mean() - abs_per.sem(), abs_per.mean() + abs_per.sem(), color=K.COLOR["nimitta"],
                   alpha=0.2, lw=0)
    a.plot(mids, abs_per.mean(), "-o", color=K.COLOR["nimitta"], ms=3)
    for yv, txt in [(0, "EC rest"), (refs[WELCH]["EO rest"], "EO rest")]:
        a.text(1.02, yv, txt, transform=a.get_yaxis_transform(), fontsize=K.fs(6), va="center")
    a.set(xlabel="Time since eye closure (s)", ylabel="Band power relative to\nEC rest (log$_{10}$)",
          title=f"Rounds lasting $\\geq$150 s (n = {long.participant.nunique()})")
    K.save(fig, OUT, "figS2_timecourse_seconds")

    pd.DataFrame(BOOT).round(5).to_csv(f"{OUT}/mixed_bootstrap.csv", index=False)
    pd.DataFrame(FADE).round(5).to_csv(f"{OUT}/fade_window.csv", index=False)
    with open(f"{OUT}/secondary_prespecified.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
