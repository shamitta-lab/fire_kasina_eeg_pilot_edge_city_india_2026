#!/usr/bin/env python3
"""
06_secondary_frontal_theta.py - SECONDARY (not prespecified): frontal midline theta at Fz.

Fz is electrically independent of the (bridged) posterior electrodes, and frontal midline theta
is one of the most often reported EEG correlates of focused-attention meditation. The comparisons
are restricted to the three EYES-CLOSED conditions, so blinks cannot drive them.
Outcome  periodic Fz theta: mean aperiodic-removed log10 power 4-8 Hz (FOOOF, fz_theta_per)
Tests    body scan - EC rest, nimitta - EC rest, nimitta - body scan (paired; Holm within family)
Checks   Welch theta band power; without participants whose Fz was noisy in EC rest
         (Fz SD > 3 x posterior median SD); mixed model with eye activity covariate; how many
         spectra show an actual theta peak.
Outputs  results/4_secondary_frontal_theta/: frontal_theta.csv, frontal_theta.txt,
         fig4_frontal_theta.pdf/.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import kasina_common as K

OUT = K.outdir("4_secondary_frontal_theta")
Y = "fz_theta_per"
CONTRASTS = [("bodyscan", "rest_closed", "Fz"), ("nimitta", "rest_closed", "Fz"), ("nimitta", "bodyscan", "Fz")]
NAMES = ["Body scan $-$ EC rest", "Nimitta $-$ EC rest", "Nimitta $-$ body scan"]
EC_CONDS = ["rest_closed", "bodyscan", "nimitta"]
LINES = []


def log(s=""):
    print(s)
    LINES.append(s)


def main():
    K.setup_style()
    cd, sg = K.load("all_conditions.csv"), K.load("all_segments.csv")
    noisy = cd[(cd.condition == "rest_closed") & (cd.fz_sd_ratio > 3)].participant.tolist()
    log(f"Participants with noisy Fz in EC rest (SD ratio > 3): {noisy or 'none'}")
    log("Fz SD ratio in EC rest: " + ", ".join(f"{p} {v:.2f}" for p, v in
                                              cd[cd.condition == 'rest_closed'].set_index('participant').fz_sd_ratio.items()))
    for c in EC_CONDS:
        s = cd[cd.condition == c]
        log(f"  {c:<12} theta peak (4-8 Hz) found in {s.fz_theta_cf.notna().sum()}/{len(s)} spectra; FOOOF R2 median {s.fz_r2.median():.3f}")

    res = []
    for y, lab, data in [(Y, "periodic theta (FOOOF) - main", cd), ("fz_theta_log10", "theta band power (Welch)", cd),
                         (Y, "periodic theta, without noisy Fz", cd[~cd.participant.isin(noisy)])]:
        t = K.contrast_table(data, CONTRASTS, y)
        t["variant"] = lab
        res.append(t)
    res = pd.concat(res, ignore_index=True)
    res.round(5).to_csv(f"{OUT}/frontal_theta.csv", index=False)
    for _, r in res.iterrows():
        log(f"  [{r.variant}] {r.contrast:<24} n={r.n:2d} diff {r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] "
            f"d_z {r.dz:+.2f} p {r.p_t:.4f} (Holm {r.p_t_holm:.4f}) BF10 {r.bf10:.3g} BF01 {r.bf01:.3g}")

    d = sg[sg.condition.isin(EC_CONDS)].dropna(subset=[Y, "eye_p2p_uv_mean"]).copy()
    d["eye_z"] = (d.eye_p2p_uv_mean - d.eye_p2p_uv_mean.mean()) / d.eye_p2p_uv_mean.std()
    m = smf.mixedlm(f"{Y} ~ C(condition, Treatment('rest_closed')) + eye_z", d, groups=d["participant"]).fit(reml=True)
    log("\nMixed model (segment level, eyes-closed conditions):\n" + m.summary().tables[1].to_string())

    # ---- Figure 4 ----
    fig = plt.figure(figsize=K.size(K.DOUBLE, 100 * K.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.7, 1.0], hspace=0.62, wspace=0.38)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :].subgridspec(1, 3, width_ratios=[0.20, 0.50, 0.30])[0, 1])

    specs = {c: [] for c in EC_CONDS}
    for sub in sorted(cd.participant.unique()):
        z = np.load(f"{K.FEAT}/{sub}_spectra.npz")
        ff = z["fooof_freqs"]
        for c in EC_CONDS:
            if f"{c}__fz_flat" in z.files and not cd[(cd.participant == sub) & (cd.condition == c)].empty:
                specs[c].append(z[f"{c}__fz_flat"])
    sel = ff <= 20
    ax_a.axvspan(4, 8, color=K.GRID, lw=0, zorder=0)
    ax_a.axhline(0, color=K.MUTED, lw=0.6)
    for c, arr in specs.items():
        arr = np.array(arr)
        m_, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax_a.fill_between(ff[sel], (m_ - se)[sel], (m_ + se)[sel], color=K.COLOR[c], alpha=0.15, lw=0)
        ax_a.plot(ff[sel], m_[sel], color=K.COLOR[c], ls=K.LSTYLE[c], lw=1.0, label=K.SHORT[c])
    ax_a.text(6, ax_a.get_ylim()[1], "theta", ha="center", va="top", fontsize=K.fs(6), color=K.INK2)
    ax_a.set(xlabel="Frequency (Hz)", ylabel="Power above aperiodic\n(log$_{10}$)", xlim=(2, 20),
             xticks=[4, 8, 12, 16, 20])
    ax_a.legend(loc="upper right", handlelength=1.6)
    ax_a.set_title("Fz, aperiodic-removed spectrum")
    K.panel(ax_a, "A", x=-0.2)

    wide = cd.pivot_table(index="participant", columns="condition", values=Y)
    n = K.paired_dots(ax_b, wide, EC_CONDS, "Periodic theta at Fz, 4$-$8 Hz\n(log$_{10}$ power above aperiodic)", violin=True)
    ax_b.set_title(f"Periodic frontal theta (n = {n})")
    K.panel(ax_b, "B", x=-0.24)

    fo = res[res.variant.str.endswith("main")].reset_index(drop=True)
    fo["p_show"] = fo["p_t_holm"]
    K.forest(ax_c, fo, NAMES, "Difference (log$_{10}$, 95% CI)")
    ax_c.set_title("Paired contrasts, periodic Fz theta (Holm-corrected p)", x=-0.42)
    K.panel(ax_c, "C", x=-0.62, y=1.08)
    K.save(fig, OUT, "figS3_frontal_theta")
    with open(f"{OUT}/frontal_theta.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
