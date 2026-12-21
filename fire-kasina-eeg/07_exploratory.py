#!/usr/bin/env python3
"""
07_exploratory.py - EXPLORATORY / post hoc analyses (not prespecified; interpret as hypothesis-generating).

E1  Full spectrum: cluster-based permutation test over 2-40 Hz on the posterior-region log10
    power spectrum (paired differences; cluster-forming threshold two-sided p < .05; 10,000
    sign-flip permutations): nimitta - EC rest, body scan - EC rest, nimitta - body scan.
E2  Aperiodic (1/f) exponent of the posterior spectrum (FOOOF): EC vs EO, nimitta vs EC,
    body scan vs EC, nimitta vs body scan, candle vs EO (Holm within family).
E3  Vividness as a trait: Spearman correlation (bootstrap 95 % CI) of each person's mean
    vividness rating with periodic alpha in every condition and with the nimitta - EC difference;
    leave-one-out range and without sub22. Excludes sub09 (no vividness ratings).
E4  Nimitta vs candle gaze, nimitta vs EO rest, candle vs EO rest (periodic alpha; Holm within family).
Outputs results/5_exploratory/: exploratory.txt, *.csv, fig5_spectrum_aperiodic.pdf/.png,
        fig6_vividness_trait.pdf/.png
"""
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy import stats

import kasina_common as K

OUT = K.outdir("5_exploratory")
LINES = []
SPEC_CONTRASTS = [("nimitta", "rest_closed"), ("bodyscan", "rest_closed"), ("nimitta", "bodyscan")]
FMIN, FMAX = 2.0, 40.0


def log(s=""):
    print(s)
    LINES.append(s)


def load_spectra(cd):
    out = {}
    for sub in sorted(cd.participant.unique()):
        z = np.load(f"{K.FEAT}/{sub}_spectra.npz")
        f = z["freqs"]
        have = set(cd[cd.participant == sub].condition)
        out[sub] = {c: np.log10(z[f"{c}__post_psd"]) for c in K.COND_ORDER if c in have and f"{c}__post_psd" in z.files}
    return f, out


def main():
    K.setup_style()
    mne.set_log_level("ERROR")
    cd = K.load("all_conditions.csv")

    # ---- E1 cluster test ----
    log("E1. Cluster-based permutation test, posterior log10 spectrum 2-40 Hz")
    f, spec = load_spectra(cd)
    sel = (f >= FMIN) & (f <= FMAX)
    diffs, clusters = {}, []
    for a, b in SPEC_CONTRASTS:
        subs = [s for s in spec if a in spec[s] and b in spec[s]]
        X = np.array([spec[s][a][sel] - spec[s][b][sel] for s in subs])
        thr = stats.t.ppf(0.975, len(subs) - 1)
        t_obs, cl, p_cl, _ = mne.stats.permutation_cluster_1samp_test(X, threshold=thr, n_permutations=10000, tail=0,
                                                                      out_type="mask", seed=0)
        diffs[(a, b)] = (X, cl, p_cl)
        for m_, p in zip(cl, p_cl):
            fr = f[sel][m_]
            clusters.append(dict(contrast=f"{a} - {b}", f_low=fr.min(), f_high=fr.max(), p=p,
                                 sign="+" if t_obs[m_].mean() > 0 else "-", n=len(subs)))
            log(f"  {a} - {b}: cluster {fr.min():.1f}-{fr.max():.1f} Hz ({'higher' if t_obs[m_].mean() > 0 else 'lower'}), "
                f"p = {p:.4f}  (n = {len(subs)})")
        if not len(cl):
            log(f"  {a} - {b}: no clusters")
    pd.DataFrame(clusters).to_csv(f"{OUT}/spectrum_clusters.csv", index=False)

    # ---- E2 aperiodic exponent ----
    log("\nE2. Aperiodic exponent (posterior region, FOOOF 2-40 Hz)")
    ex_contr = [("rest_closed", "rest_open", "exp"), ("nimitta", "rest_closed", "exp"), ("bodyscan", "rest_closed", "exp"),
                ("nimitta", "bodyscan", "exp"), ("candle", "rest_open", "exp")]
    ex = K.contrast_table(cd, ex_contr, "post_exponent")
    ex.round(5).to_csv(f"{OUT}/aperiodic_exponent.csv", index=False)
    for c in K.COND_ORDER:
        v = cd[cd.condition == c].post_exponent
        log(f"  {c:<12} exponent {v.mean():.3f} (SD {v.std():.3f})")
    for _, r in ex.iterrows():
        log(f"  {r.contrast:<24} {r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] d_z {r.dz:+.2f} "
            f"p {r.p_t:.4f} (Holm {r.p_t_holm:.4f}) BF10 {r.bf10:.3g}")

    # ---- E3 vividness trait ----
    log("\nE3. Mean vividness rating vs periodic alpha (between people; excludes " + ", ".join(K.NO_VIVIDNESS) + ")")
    cdv = cd[~cd.participant.isin(K.NO_VIVIDNESS)]
    viv = cdv[cdv.condition == "nimitta"].set_index("participant")["rating_vividness_1_10_mean"].dropna()
    wide = cdv.pivot_table(index="participant", columns="condition", values=K.PRIMARY)
    wide["nim_minus_ec"] = wide["nimitta"] - wide["rest_closed"]
    rows = []
    for c, lab in [("rest_open", "EO rest"), ("rest_closed", "EC rest"), ("bodyscan", "Body scan"),
                   ("candle", "Candle gaze"), ("nimitta", "Nimitta"), ("nim_minus_ec", "Nimitta $-$ EC rest")]:
        j = pd.concat([viv, wide[c]], axis=1, keys=["viv", "y"]).dropna()
        rho, lo, hi = K.bootstrap_spearman(j.viv, j.y)
        p = stats.spearmanr(j.viv, j.y)[1]
        loo = [stats.spearmanr(j.drop(i).viv, j.drop(i).y)[0] for i in j.index]
        j22 = j.drop("sub22", errors="ignore")
        rho22 = stats.spearmanr(j22.viv, j22.y)[0]
        rows.append(dict(measure=lab, n=len(j), rho=rho, ci_low=lo, ci_high=hi, p=p, loo_min=min(loo), loo_max=max(loo),
                         rho_without_sub22=rho22))
        log(f"  {lab.replace('$-$', '-'):<20} rho {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] p = {p:.4f}  leave-one-out "
            f"{min(loo):+.2f} to {max(loo):+.2f}; without sub22 {rho22:+.2f}  (n = {len(j)})")
    vt = pd.DataFrame(rows)
    vt.round(4).to_csv(f"{OUT}/vividness_trait.csv", index=False)

    # ---- E4 nimitta vs candle / EO ----
    log("\nE4. Periodic alpha: nimitta vs candle gaze and eyes-open rest")
    e4 = K.contrast_table(cd, [("nimitta", "candle", "e4"), ("nimitta", "rest_open", "e4"), ("candle", "rest_open", "e4")],
                          K.PRIMARY)
    e4.round(5).to_csv(f"{OUT}/nimitta_candle_eo.csv", index=False)
    for _, r in e4.iterrows():
        log(f"  {r.contrast:<24} {r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] d_z {r.dz:+.2f} "
            f"p {r.p_t:.4f} (Holm {r.p_t_holm:.4f}) BF10 {r.bf10:.3g}")

    # ---- Figure 5: spectrum + aperiodic ----
    fig, ax = plt.subplots(1, 2, figsize=K.size(K.DOUBLE, 62 * K.MM), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
    a = ax[0]
    ff = f[sel]
    a.axhline(0, color=K.MUTED, lw=0.6)
    ybar = {}
    for (ca, cb), col, ls in [(("nimitta", "rest_closed"), K.COLOR["nimitta"], "-"),
                              (("bodyscan", "rest_closed"), K.COLOR["bodyscan"], "-"),
                              (("nimitta", "bodyscan"), K.INK2, (0, (3, 1.5)))]:
        X, cl, p_cl = diffs[(ca, cb)]
        m_, se = X.mean(0), X.std(0, ddof=1) / np.sqrt(len(X))
        ci = stats.t.ppf(0.975, len(X) - 1) * se
        a.fill_between(ff, m_ - ci, m_ + ci, color=col, alpha=0.18 if ls == "-" else 0.10, lw=0)
        a.plot(ff, m_, color=col, ls=ls, lw=1.1, label=f"{K.SHORT[ca]} $-$ {K.SHORT[cb]}")
        ybar[(ca, cb)] = (cl, p_cl, col)
    lo = a.get_ylim()[0]
    for k, ((ca, cb), (cl, p_cl, col)) in enumerate(ybar.items()):
        yb = lo - 0.035 * (k + 1)
        for m_, p in zip(cl, p_cl):
            if p < 0.05:
                fr = ff[m_]
                a.plot([fr.min(), fr.max()], [yb, yb], color=col, lw=2.2, solid_capstyle="butt")
                lab = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
                if fr.max() > FMAX - 6:   # cluster at the right edge: label to its left
                    a.text(fr.min() - 0.4, yb, lab, fontsize=K.fs(5.5), va="center", ha="right", color=col)
                else:
                    a.text(fr.max() + 0.4, yb, lab, fontsize=K.fs(5.5), va="center", color=col)
    a.set(xlim=(FMIN, FMAX), xlabel="Frequency (Hz)", ylabel="Difference in log$_{10}$ power\n(mean, 95% CI)")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.17), handlelength=1.8, fontsize=K.fs(6))
    a.set_title("Posterior spectrum, paired differences")
    K.panel(a, "A", x=-0.16)

    a = ax[1]
    wide_e = cd.pivot_table(index="participant", columns="condition", values="post_exponent")
    order = ["rest_open", "rest_closed", "bodyscan", "candle", "nimitta"]
    n = K.paired_dots(a, wide_e, order, "Aperiodic exponent")
    a.set_title(f"1/f slope (n = {n}); steeper = higher")
    # significance brackets: every tested contrast, Holm-corrected p (same family as aperiodic_exponent.csv)
    ex_p = {frozenset((r.a, r.b)): r.p_t_holm for r in ex.itertuples()}
    top = np.nanmax(wide_e[order].values)
    step = 0.17
    brackets = [("rest_open", "rest_closed", 0), ("rest_closed", "bodyscan", 0), ("rest_open", "candle", 1),
                ("rest_closed", "nimitta", 2), ("bodyscan", "nimitta", 3)]
    for c1, c2, lvl in brackets:
        p = ex_p.get(frozenset((c1, c2)))
        if p is None:
            continue
        x1, x2 = order.index(c1), order.index(c2)
        y = top + 0.08 + lvl * step
        a.plot([x1, x1, x2, x2], [y - 0.025, y, y, y - 0.025], color=K.INK2, lw=0.6)
        txt = ("p < 0.001" if p < 0.001 else f"p = {p:.3f}") if p < 0.1 else "n.s."
        a.text((x1 + x2) / 2, y + 0.01, txt, ha="center", va="bottom", fontsize=K.fs(5.5),
               color=K.INK if p < 0.05 else K.INK2, fontweight="bold" if p < 0.05 else "normal")
    a.set_ylim(top=top + 0.08 + 3 * step + 0.12)
    K.panel(a, "B", x=-0.24)
    K.save(fig, OUT, "fig5_spectrum_aperiodic")

    # ---- Figure 6: vividness trait ----
    fig, ax = plt.subplots(1, 2, figsize=K.size(K.DOUBLE * 0.85, 60 * K.MM), gridspec_kw=dict(wspace=0.95, width_ratios=[1, 1.0]))
    a = ax[0]
    j = pd.concat([viv, wide["rest_closed"]], axis=1, keys=["viv", "y"]).dropna()
    rng = np.random.default_rng(0)
    xs = np.linspace(j.viv.min(), j.viv.max(), 50)
    boots = []
    for _ in range(2000):
        s = j.sample(len(j), replace=True, random_state=int(rng.integers(1e9)))
        if s.viv.nunique() > 1:
            boots.append(np.polyval(np.polyfit(s.viv, s.y, 1), xs))
    boots = np.array(boots)
    a.fill_between(xs, np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0), color=K.GRID, lw=0)
    a.plot(xs, np.polyval(np.polyfit(j.viv, j.y, 1), xs), color=K.INK, lw=1)
    a.scatter(j.viv, j.y, s=12, color=K.INK, edgecolor="white", lw=0.4, zorder=3)
    r = vt[vt.measure == "EC rest"].iloc[0]
    a.text(0.97, 0.96, f"$\\rho$ = {r.rho:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]\n{K.fmt_p(r.p)}, n = {r.n}".replace("-", "−"),
           transform=a.transAxes, ha="right", va="top", fontsize=K.fs(6))
    a.set(xlabel="Mean nimitta vividness rating (1$-$10)", ylabel="Periodic alpha in EC rest\n(log$_{10}$ above aperiodic)")
    a.set_title("Recorded before the flame was lit")
    K.panel(a, "A", x=-0.36)

    a = ax[1]
    ys = np.arange(len(vt))[::-1]
    a.axvline(0, color=K.MUTED, lw=0.6)
    for y, (_, rr) in zip(ys, vt.iterrows()):
        a.plot([rr.ci_low, rr.ci_high], [y, y], color=K.INK, lw=1)
        a.plot(rr.rho, y, "o", color=K.INK, ms=3.8, mec="white", mew=0.4)
    a.axhline(0.5, color=K.GRID, lw=0.6)
    a.set_yticks(ys, vt.measure)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set(xlim=(-1, 1), xlabel="Spearman $\\rho$ with vividness\n(bootstrap 95% CI)", ylim=(-0.6, len(vt) - 0.4))
    a.set_title("All conditions vs the nimitta effect")
    K.panel(a, "B", x=-0.62)
    K.save(fig, OUT, "fig6_vividness_trait")

    with open(f"{OUT}/exploratory.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
