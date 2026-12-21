#!/usr/bin/env python3
"""
03_main_analyses.py - MAIN analyses (prespecified in the Substack post of 18 Oct 2026).

Outcome  periodic posterior alpha, IAF +-2 Hz, FOOOF, O1/Oz/O2/PO7/PO8  (post_alpha_per_iaf)
Unit     one value per participant x condition (FOOOF on the mean spectrum of kept epochs)
Tests    paired t-test (+ Wilcoxon, exact sign-flip permutation, JZS Bayes factor, d_z, 95 % CI)
    check  eyes-closed rest vs eyes-open rest                    (manipulation check)
    H1     nimitta vs eyes-closed rest                           (predicted: lower)
    H3     body scan vs eyes-closed rest                         (predicted: no decrease)
           -> also TOST equivalence (+-0.5 d_z) and BF01
    extra  nimitta vs body scan                                  (not prespecified)
Robustness (H1, H3): IRASA, Welch band power, fixed 8-13 Hz, the Substack set Oz/PO7/PO8/Pz,
           eye-event epochs removed in eyes-closed conditions,
           without sub09 + sub22, mixed model on segment level with eye-activity and
           sleepiness covariates.
Outputs  results/1_main/: main_contrasts.csv, robustness.csv, mixed_models.txt,
         fig1_main.pdf/.png, figS1_robustness.pdf/.png
"""
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import kasina_common as K

OUT = K.outdir("1_main")
CONTRASTS = [("rest_closed", "rest_open", "check"), ("nimitta", "rest_closed", "H1"),
             ("bodyscan", "rest_closed", "H3"), ("nimitta", "bodyscan", "not prespecified")]
NAMES = {"check": "EC $-$ EO rest (check)", "H1": "Nimitta $-$ EC rest (H1)",
         "H3": "Body scan $-$ EC rest (H3)", "not prespecified": "Nimitta $-$ body scan"}


def main():
    K.setup_style()
    cd = K.load("all_conditions.csv")
    sg = K.load("all_segments.csv")

    # Optional robustness row from 11_timecourse_cutoff.py: nimitta after the early dip only
    # (leave-one-out cutoff per participant); other conditions unchanged. Rerun this script after 11.
    rob_map = dict(K.ROBUSTNESS)
    late_path = os.path.join(K.ROOT, "results", "8_timecourse_cutoff", "nimitta_after_cutoff.csv")
    if os.path.exists(late_path):
        lt = pd.read_csv(late_path).set_index("participant")
        cd["post_alpha_per_iaf_late"] = cd[K.PRIMARY]
        m = cd.condition == "nimitta"
        cd.loc[m, "post_alpha_per_iaf_late"] = cd.loc[m, "participant"].map(lt["nimitta_after_cutoff"])
        rob_map["post_alpha_per_iaf_late"] = f"Nimitta after early dip (from {lt.cutoff_s.median():.0f} s)"

    # ---- main contrasts (each hypothesis its own family: no correction) ----
    main = K.contrast_table(cd, CONTRASTS, K.PRIMARY)
    main["label"] = main["family"].map(NAMES)
    main.round(5).to_csv(f"{OUT}/main_contrasts.csv", index=False)

    # ---- robustness ----
    rob = []
    for col, lab in rob_map.items():
        t = K.contrast_table(cd, CONTRASTS, col)
        t["variant"] = lab
        rob.append(t)
    t = K.contrast_table(cd[~cd.participant.isin(K.EXCLUDE_SENS)], CONTRASTS, K.PRIMARY)
    t["variant"] = "Primary, without " + " and ".join(K.EXCLUDE_SENS)
    rob.append(t)
    rob = pd.concat(rob, ignore_index=True)
    rob.round(5).to_csv(f"{OUT}/robustness.csv", index=False)

    lines = []
    d = sg.dropna(subset=[K.PRIMARY, "eye_p2p_uv_mean", "kss_after_block"]).copy()
    d["eye_z"] = (d.eye_p2p_uv_mean - d.eye_p2p_uv_mean.mean()) / d.eye_p2p_uv_mean.std()
    mm = {}
    for ref in ["rest_closed", "bodyscan"]:
        m = smf.mixedlm(f"{K.PRIMARY} ~ C(condition, Treatment('{ref}')) + eye_z + kss_after_block", d,
                        groups=d["participant"]).fit(reml=True)
        mm[ref] = m
        lines.append(f"===== reference = {ref} | {len(d)} segments, {d.participant.nunique()} participants\n"
                     f"{m.summary().tables[1].to_string()}\n")
    # participant bootstrap of the condition and covariate terms (Wald z p-values are liberal with ~19 people)
    boot = []
    for ref, terms in [("rest_closed", [f"C(condition, Treatment('rest_closed'))[T.{c}]" for c in ("nimitta", "bodyscan")]
                        + ["eye_z", "kss_after_block"]),
                       ("bodyscan", ["C(condition, Treatment('bodyscan'))[T.nimitta]"])]:
        fit = lambda x, ref=ref: smf.mixedlm(f"{K.PRIMARY} ~ C(condition, Treatment('{ref}')) + eye_z + kss_after_block",
                                            x, groups=x["participant"]).fit(reml=True)
        for t, v in K.boot_mixed(fit, d, terms).items():
            boot.append(dict(model=f"reference {ref}", term=t, **v))
            lines.append(f"bootstrap, reference {ref}: {t} {v['est']:+.3f} {K.fmt_boot(v)} (Wald p = {v['p_wald']:.4f})")
    pd.DataFrame(boot).round(5).to_csv(f"{OUT}/mixed_models_bootstrap.csv", index=False)
    with open(f"{OUT}/mixed_models.txt", "w") as fh:
        fh.write("\n".join(lines))

    # ---- Figure 1 ----
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=K.size(K.DOUBLE, 108 * K.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.75, 1.0], hspace=0.62, wspace=0.38)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :].subgridspec(1, 3, width_ratios=[0.20, 0.50, 0.30])[0, 1])

    # a: group spectra
    specs, iafs = {c: [] for c in ["rest_open", "rest_closed", "bodyscan", "nimitta"]}, []
    for sub in sorted(cd.participant.unique()):
        z = np.load(f"{K.FEAT}/{sub}_spectra.npz")
        f = z["freqs"]
        iafs.append(float(z["iaf"]))
        for c in specs:
            key = f"{c}__post_psd"
            if key in z.files and not (c == "nimitta" and sub not in set(cd[cd.condition == "nimitta"].participant)):
                specs[c].append(np.log10(z[key]))
    sel = (f >= 2) & (f <= 30)
    band = (np.mean(iafs) - 2, np.mean(iafs) + 2)
    ax_a.axvspan(*band, color=K.GRID, lw=0, zorder=0)
    for c, arr in specs.items():
        arr = np.array(arr)
        m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax_a.fill_between(f[sel], (m - se)[sel], (m + se)[sel], color=K.COLOR[c], alpha=0.15, lw=0)
        ax_a.plot(f[sel], m[sel], color=K.COLOR[c], ls=K.LSTYLE[c], lw=1.0, label=K.SHORT[c])
    ax_a.set(xlabel="Frequency (Hz)", ylabel="Power, log$_{10}$ ($\\mu$V$^2$/Hz)", xlim=(2, 30))
    ax_a.text(np.mean(band), ax_a.get_ylim()[0] + 0.03 * np.ptp(ax_a.get_ylim()), "mean\nIAF $\\pm$2 Hz",
              ha="center", va="bottom", fontsize=K.fs(5.5), color=K.INK2)
    ax_a.legend(loc="upper right", handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    ax_a.set_title("Posterior spectrum")
    K.panel(ax_a, "A", x=-0.2)

    # b: per participant
    wide = cd.pivot_table(index="participant", columns="condition", values=K.PRIMARY)
    # eyes open (EO rest, candle gaze: reference, not part of H1/H3) | gap | eyes closed
    n = K.paired_dots(ax_b, wide, ["rest_open", "candle", "rest_closed", "bodyscan", "nimitta"],
                      "Periodic alpha, IAF $\\pm$2 Hz\n(log$_{10}$ power above aperiodic)", violin=True, split=2)
    ax_b.axvline(1.8, color=K.MUTED, lw=0.5, ls=":", zorder=0)
    for x, lab in [(0.5, "Eyes open"), (3.6, "Eyes closed")]:
        ax_b.text(x, -0.19, lab, transform=ax_b.get_xaxis_transform(), ha="center", va="top", fontsize=K.fs(6),
                  color=K.INK2, style="italic")
    ax_b.set_title(f"Periodic alpha (n = {n})")
    K.panel(ax_b, "B", x=-0.24)

    # c: forest
    fo = main.set_index("family").loc[["check", "H1", "H3", "not prespecified"]].reset_index()
    fo["p_show"] = fo["p_t"]
    h3 = fo.index[fo.family == "H3"][0]
    K.forest(ax_c, fo, fo["family"].map(NAMES), "Difference (log$_{10}$, 95% CI)",
             equiv=(len(fo) - 1 - h3, fo.loc[h3, "equiv_bound"]))
    ax_c.set_title("Paired contrasts, periodic alpha IAF $\\pm$2 Hz", x=-0.42)
    K.panel(ax_c, "C", x=-0.62, y=1.08)
    K.save(fig, OUT, "fig2_alpha")

    # ---- Figure S1: robustness ----
    fig, axes = plt.subplots(1, 2, figsize=K.size(K.DOUBLE * 0.80, 58 * K.MM), sharey=True)
    variants = list(rob_map.values()) + ["Primary, without " + " and ".join(K.EXCLUDE_SENS)]
    short = {"post_alpha_per_iaf": "Primary (FOOOF, IAF \u00b12 Hz)", "post_alpha_irasa_iaf": "IRASA",
             "post_alpha_log10_iaf": "Band power (Welch)", "post_alpha_per_813": "FOOOF, 8\u201313 Hz",
             "pre_alpha_per_iaf": "Prespecified electrodes", "post_alpha_per_iaf_eyeclean": "Eye-event epochs removed",
             "post_alpha_per_iaf_late": "Nimitta after the early dip"}
    ylabels = [short.get(k, v) for k, v in rob_map.items()] + ["Without " + " and ".join(K.EXCLUDE_SENS)]
    for ax, fam, title in [(axes[0], "H1", "H1: Nimitta \u2212 EC rest"), (axes[1], "H3", "H3: Body scan \u2212 EC rest")]:
        r = rob[rob.family == fam].set_index("variant").loc[variants].reset_index()
        r["p_show"] = r["p_t"]
        K.forest(ax, r, ylabels,
                 "Difference (variant units, 95% CI)", annotate=False)
        for y, (_, row) in zip(np.arange(len(r))[::-1], r.iterrows()):
            ax.text(1.01, y, f"d$_z$ {row.dz:+.2f}".replace("-", "\u2212"), transform=ax.get_yaxis_transform(), fontsize=K.fs(6), va="center")
        ax.set_title(title)
    axes[1].tick_params(axis="y", labelleft=False)
    fig.subplots_adjust(wspace=0.25)
    K.save(fig, OUT, "figS1_robustness")

    pd.set_option("display.width", 200)
    print(main[["label", "n", "diff", "ci_low", "ci_high", "dz", "p_t", "p_perm", "bf10", "bf01", "p_tost",
                "equiv_bound", "n_a_gt_b"]].round(4).to_string(index=False))
    print(rob[rob.family.isin(["H1", "H3"])][["variant", "family", "n", "diff", "dz", "p_t", "bf10"]].round(4).to_string(index=False))
    for ref, m in mm.items():
        print(f"mixed model ref {ref}:", {k: (round(v, 3), round(m.pvalues[k], 4)) for k, v in m.params.items() if "condition" in k or k in ("eye_z", "kss_after_block")})


if __name__ == "__main__":
    main()
