#!/usr/bin/env python3
"""
05_secondary_drowsiness.py - SECONDARY: checks that drowsiness / time-on-task does not explain
the nimitta effect (added because the condition order was fixed; not prespecified).

D1  Nimitta ROUND 1 alone vs eyes-closed rest, body scan and eyes-open rest (primary outcome).
    Round 1 starts a few minutes after the body scan, so slowly accumulating drowsiness
    cannot produce an effect here.
D2  Drift across rounds, candle gaze (identical stimulus repeated over time = drift probe) and
    nimitta: last vs first round (paired) and alpha ~ round + (1 | participant).
D3  Self-rated sleepiness (KSS 1-9) after each block; KSS after the kasina vs after the body scan;
    mixed model alpha ~ condition + eye activity + KSS_within + KSS_between + (1 | participant).
Outputs results/3_secondary_drowsiness/: drowsiness.txt, fig3_drowsiness.pdf/.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import kasina_common as K

OUT = K.outdir("3_secondary_drowsiness")
LINES = []


BOOT = []


def log(s=""):
    print(s)
    LINES.append(s)


def main():
    K.setup_style()
    cd, sg = K.load("all_conditions.csv"), K.load("all_segments.csv")
    wide = cd.pivot_table(index="participant", columns="condition", values=K.PRIMARY)
    nim = sg[sg.condition == "nimitta"].dropna(subset=[K.PRIMARY]).copy()
    can = sg[sg.condition == "candle"].dropna(subset=[K.PRIMARY]).copy()

    log("D1. Nimitta round 1 vs reference conditions (primary outcome)")
    r1 = nim[nim["round"] == 1].set_index("participant")[K.PRIMARY]
    d1 = []
    for ref in ["rest_closed", "bodyscan", "rest_open"]:
        j = pd.concat([r1, wide[ref]], axis=1, keys=["r1", ref]).dropna()
        r = K.paired(j["r1"], j[ref])
        allr = K.paired(*wide[["nimitta", ref]].dropna().T.values)
        d1.append(dict(ref=ref, **{f"r1_{k}": v for k, v in r.items()}, **{f"all_{k}": v for k, v in allr.items()}))
        log(f"  round 1 - {ref:<12} {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] d_z {r['dz']:+.2f} "
            f"{K.fmt_p(r['p_t'])} BF10 {r['bf10']:.3g}  ({r['n'] - r['n_a_gt_b']}/{r['n']} lower)   "
            f"[all rounds: {allr['diff']:+.3f}]")
    d1 = pd.DataFrame(d1)

    log("\nD2. Drift across rounds")
    drift = {}
    for name, d in [("candle", can), ("nimitta", nim)]:
        g = d.sort_values("round").groupby("participant")
        fl = pd.DataFrame({"first": g[K.PRIMARY].first(), "last": g[K.PRIMARY].last(), "n": g.size()})
        fl = fl[fl.n >= 2]
        r = K.paired(fl["last"], fl["first"])
        m = smf.mixedlm(f"{K.PRIMARY} ~ round", d, groups=d["participant"]).fit(reml=True)
        ci = m.conf_int().loc["round"]
        drift[name] = (d, m)
        b = K.boot_mixed(lambda x: smf.mixedlm(f"{K.PRIMARY} ~ round", x, groups=x["participant"]).fit(reml=True),
                         d, ["round"])["round"]
        BOOT.append(dict(model=f"drift {name}", term="round", **b))
        log(f"  {name:<8} last - first round {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
            f"{K.fmt_p(r['p_t'])} (n = {r['n']});  slope per round {m.params['round']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] "
            f"{K.fmt_p(m.pvalues['round'])} ({len(d)} rounds, {d.participant.nunique()} people)")
        log(f"           slope per round, {K.fmt_boot(b)}")

    log("\nD3. Self-rated sleepiness (KSS)")
    kss = cd.drop_duplicates("participant").set_index("participant")[["kss_checkin"]]
    for c, point in [("rest_closed", "kss_ec"), ("rest_open", "kss_eo"), ("bodyscan", "kss_bs"), ("nimitta", "kss_kasina")]:
        kss[point] = cd[cd.condition == c].set_index("participant")["kss_after_block"]
    kss["kss_kasina"] = kss["kss_kasina"].fillna(cd[cd.condition == "candle"].set_index("participant")["kss_after_block"])
    for col in kss:
        log(f"  {col:<12} mean {kss[col].mean():.2f} (SD {kss[col].std():.2f})")
    j = kss[["kss_kasina", "kss_bs"]].dropna()
    r = K.paired(j["kss_kasina"], j["kss_bs"])
    log(f"  after kasina - after body scan: {r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}], "
        f"Wilcoxon p = {r['p_wilcoxon']:.3f}, {r['n_a_gt_b']}/{r['n']} sleepier after kasina")
    d = sg.dropna(subset=[K.PRIMARY, "eye_p2p_uv_mean", "kss_after_block"]).copy()
    d["eye_z"] = (d.eye_p2p_uv_mean - d.eye_p2p_uv_mean.mean()) / d.eye_p2p_uv_mean.std()
    d["kss_between"] = d.groupby("participant")["kss_after_block"].transform("mean")
    d["kss_within"] = d["kss_after_block"] - d["kss_between"]
    d["kss_between"] -= d["kss_between"].mean()
    m = smf.mixedlm(f"{K.PRIMARY} ~ C(condition, Treatment('rest_closed')) + eye_z + kss_within + kss_between", d,
                    groups=d["participant"]).fit(reml=True)
    kterms = ["C(condition, Treatment('rest_closed'))[T.nimitta]", "kss_within", "kss_between", "eye_z"]
    kb = K.boot_mixed(lambda x: smf.mixedlm(f"{K.PRIMARY} ~ C(condition, Treatment('rest_closed')) + eye_z + kss_within "
                                            f"+ kss_between", x, groups=x["participant"]).fit(reml=True), d, kterms)
    for k in kterms:
        BOOT.append(dict(model="sleepiness model", term=k, **kb[k]))
    for k in kterms:
        ci = m.conf_int().loc[k]
        log(f"  mixed model {k.replace('C(condition, Treatment(' + chr(39) + 'rest_closed' + chr(39) + '))[T.', '').rstrip(']'):<12} "
            f"{m.params[k]:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] {K.fmt_p(m.pvalues[k])}; {K.fmt_boot(kb[k])}")

    # ---- Figure 3 ----
    fig, ax = plt.subplots(1, 3, figsize=K.size(K.DOUBLE, 58 * K.MM), gridspec_kw=dict(wspace=0.62, width_ratios=[1.1, 1, 1]))
    a = ax[0]
    ys = np.arange(len(d1))[::-1]
    a.axvline(0, color=K.MUTED, lw=0.6)
    for y, (_, r) in zip(ys, d1.iterrows()):
        a.plot([r.r1_ci_low, r.r1_ci_high], [y + 0.13, y + 0.13], color=K.COLOR["nimitta"], lw=1)
        a.plot(r.r1_diff, y + 0.13, "o", color=K.COLOR["nimitta"], ms=3.8, mec="white", mew=0.4)
        a.plot([r.all_ci_low, r.all_ci_high], [y - 0.13, y - 0.13], color=K.INK, lw=1)
        a.plot(r.all_diff, y - 0.13, "o", mfc="white", mec=K.INK, ms=3.6, mew=0.8)
    a.set_yticks(ys, [f"Nimitta $-$ {K.SHORT[x]}" for x in d1.ref])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set(xlabel="Difference in periodic alpha\n(log$_{10}$, 95% CI)", ylim=(-0.6, len(d1) - 0.4), xlim=(-0.42, 0.62))
    a.plot([], [], "o-", color=K.COLOR["nimitta"], ms=3.5, label="Round 1 only")
    a.plot([], [], "o-", color=K.INK, mfc="white", ms=3.5, label="All rounds")
    a.legend(loc="upper right", handlelength=1.4, borderaxespad=0.1)
    a.set_title("First nimitta round")
    K.panel(a, "A", x=-0.75)

    a = ax[1]
    a.axhline(0, color=K.MUTED, lw=0.6)
    for name, off in [("candle", -0.06), ("nimitta", 0.06)]:
        d, m = drift[name]
        d = d[d["round"] <= 3].copy()
        base = d[d["round"] == 1].set_index("participant")[K.PRIMARY]
        d["chg"] = d[K.PRIMARY] - d["participant"].map(base)
        g = d.dropna(subset=["chg"]).groupby("round")["chg"]
        a.errorbar(g.mean().index + off, g.mean(), yerr=g.sem(), fmt="-o", color=K.COLOR[name], ms=3, capsize=0,
                   lw=1, label=K.LABEL[name])
        for rnd, n in g.size().items():
            if rnd > 1:
                a.annotate(f"n={n}", (rnd + off, g.mean()[rnd]), xytext=(5, -10) if name == "candle" else (-17, 6),
                           textcoords="offset points", fontsize=K.fs(5.5), color=K.COLOR[name])
    a.set(xticks=[1, 2, 3], xlim=(0.7, 3.45), xlabel="Kasina round", ylabel="Change from round 1\n(periodic alpha, log$_{10}$)")
    a.legend(loc="upper left", handlelength=1.4)
    a.set_title("Drift across rounds")
    K.panel(a, "B", x=-0.42)

    a = ax[2]
    cols = ["kss_checkin", "kss_ec", "kss_eo", "kss_bs", "kss_kasina"]
    labs = ["Check-in", "EC rest", "EO rest", "Body scan", "Kasina"]
    sub = kss[cols].dropna()
    rng = np.random.default_rng(2)
    for i, c in enumerate(cols):
        a.scatter(i + rng.uniform(-0.12, 0.12, len(sub)), sub[c], s=6, color=K.MUTED, lw=0, zorder=1)
    a.errorbar(np.arange(len(cols)), sub.mean(), yerr=1.96 * sub.sem(), fmt="-o", color=K.INK, ms=3.5, lw=1, zorder=3)
    a.set(xticks=range(len(cols)), ylim=(0.5, 9.5), yticks=[1, 3, 5, 7, 9], ylabel="Sleepiness (KSS, 1$-$9)")
    a.set_xticklabels(labs, rotation=35, ha="right", rotation_mode="anchor")
    a.set_title(f"Self-rated sleepiness (n = {len(sub)})")
    K.panel(a, "C", x=-0.42)
    K.save(fig, OUT, "fig4_drowsiness")

    pd.DataFrame(BOOT).round(5).to_csv(f"{OUT}/mixed_bootstrap.csv", index=False)
    with open(f"{OUT}/drowsiness.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
