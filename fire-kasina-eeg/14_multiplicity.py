#!/usr/bin/env python3
"""
14_multiplicity.py - multiple-comparison plan, applied in one place.

Reads the output tables of 03-12 and applies Holm correction within each family of tests that answer
one question. Families (Supplementary Methods S9 of the paper):
  Main, prespecified          H1, H3                                   no correction (two separate predictions)
  Secondary, prespecified     H2 slope; time-course slope; last 30 s    Holm (3)
  Secondary, added            drowsiness checks                         none (looking for a confound)
                              frontal theta, 3 contrasts                Holm (3)
  Exploratory, one family per question:
    spectrum clusters (3 contrasts; cluster p already corrected over frequency) Holm across contrasts
    aperiodic exponent (5) | vividness vs alpha level (6) | nimitta vs visual conditions (3)
    self-report, between people (3) | early vs late nimitta (4) | gaze and duration, between (3)
    gaze and duration, within (3) | gaze by window (3) | 33-40 Hz by site (3) | 33-40 Hz correlations (3)
  Sensitivity analyses (robustness variants, H1 and vividness after the early dip): none
Mixed-model p-values are the participant-bootstrap p-values (K.boot_mixed), not Wald z.
As a check, Benjamini-Hochberg q-values are computed across all exploratory tests as one family.
Outputs  results/11_multiplicity/: multiplicity.csv, multiplicity.txt
"""
import os

import numpy as np
import pandas as pd

import kasina_common as K

OUT = K.outdir("11_multiplicity")
R = os.path.join(K.ROOT, "results")


def rd(rel):
    return pd.read_csv(os.path.join(R, rel))


bh = K.bh  # statsmodels multipletests(method='fdr_bh')


def main():
    rows = []

    def add(tier, family, test_id, label, p, source):
        rows.append(dict(tier=tier, family=family, id=test_id, test=label, p=float(p), source=source))

    # ---- secondary, prespecified ----
    b4 = rd("2_secondary_prespecified/mixed_bootstrap.csv").set_index("model")
    fade = rd("2_secondary_prespecified/fade_window.csv").set_index("measure")
    add("Secondary, prespecified", "H2 and time course", "B1", "H2: within-person vividness slope (bootstrap)",
        b4.loc["H2 rating_vividness_1_10", "p_boot"], "04 mixed_bootstrap")
    add("Secondary, prespecified", "H2 and time course", "B3", "Time course: slope over the nimitta (bootstrap)",
        b4.loc["time course periodic alpha (FOOOF, per epoch)", "p_boot"], "04 mixed_bootstrap")
    add("Secondary, prespecified", "H2 and time course", "B2", "Time course: last 30 s vs 30-90 s before fade",
        fade.loc[K.PRIMARY, "p_t"], "04 fade_window")

    # ---- secondary, added: frontal theta ----
    ft = rd("4_secondary_frontal_theta/frontal_theta.csv")
    ft = ft[ft.variant == "periodic theta (FOOOF) - main"]
    for i, r in enumerate(ft.itertuples(), 1):
        add("Secondary, added", "Frontal theta", f"C{5 + i}", f"Fz periodic theta, {r.contrast}", r.p_t, "06")

    # ---- exploratory ----
    X = "Exploratory"
    sc = rd("5_exploratory/spectrum_clusters.csv")
    sig = sc.groupby("contrast").p.min().sort_values()
    for c, pmin in sig.items():
        for r in sc[sc.contrast == c].itertuples():
            if r.p == pmin or r.p < 0.05:
                add(X, "Spectrum clusters", f"D-{c}", f"{c}, {r.f_low:g}-{r.f_high:g} Hz ({'higher' if r.sign == '+' else 'lower'})",
                    r.p, "07 spectrum_clusters")
    ex = rd("5_exploratory/aperiodic_exponent.csv")
    for r in ex.itertuples():
        add(X, "Aperiodic exponent", "D4-7", f"Exponent, {r.contrast}", r.p_t, "07")
    vt = rd("5_exploratory/vividness_trait.csv")
    for r in vt.itertuples():
        add(X, "Vividness vs alpha level", "D8-9", f"Mean vividness vs alpha, {r.measure}", r.p, "07")
    vc = rd("5_exploratory/nimitta_candle_eo.csv")
    for r in vc.itertuples():
        add(X, "Nimitta vs visual conditions", "D10-11", r.contrast, r.p_t, "07")
    rc = rd("5_exploratory/rating_correlations.csv")
    for r in rc[rc.p_holm.notna()].itertuples():
        add(X, "Self-report, between people", "D12-14", r.test, r.p, "08")
    ln = rd("7_aftereffect_checks/late_nimitta_contrasts.csv")
    for r in ln.itertuples():
        add(X, "Early vs late nimitta", "E1-2", r.contrast, r.p_t, "10")
    gd = rd("7_aftereffect_checks/gaze_duration_correlations.csv")
    for lev, fam in [("between", "Gaze and duration, between people"), ("within", "Gaze and duration, within people")]:
        for r in gd[gd.level.str.startswith(lev)].itertuples():
            add(X, fam, "E6, E8", r.test, r.p, "10")
    gw = rd("7_aftereffect_checks/gaze_nimitta_by_window.csv")
    for r in gw[gw.window.str.contains("matched")].itertuples():
        add(X, "Gaze by window", "E7", f"Gaze vs nimitta drop, {r.window} (rmcorr)", r.p_rm, "10")
    gi = rd("7_aftereffect_checks/gaze_nimitta_window_interaction.csv")
    add(X, "Gaze by window", "E7", "Slope difference, after 60 s minus first 60 s (bootstrap)", gi.p_boot.iloc[0], "10")
    hf = rd("7_aftereffect_checks/hf_33_40_contrasts.csv")
    for r in hf.itertuples():
        add(X, "33-40 Hz by site", "E9", f"33-40 Hz nimitta - body scan, {r.site}", r.p_t, "10")
    hc = rd("7_aftereffect_checks/hf_33_40_correlations.csv")
    for r in hc.itertuples():
        add(X, "33-40 Hz correlations", "E10", f"33-40 Hz change, {r.measure}", r.p, "10")

    d = pd.DataFrame(rows)
    d["p_holm"] = np.nan
    for fam, idx in d.groupby("family").groups.items():
        if fam == "Spectrum clusters":
            # Holm across contrasts: each contrast ranked by its smallest cluster p; its clusters share the factor
            order = list(sig.index)
            m, run = len(order), 0.0
            for k, c in enumerate(order):
                sel = d.index.isin(idx) & d.test.str.startswith(c + ",")
                run = max(run, min(1.0, (m - k) * sig[c]))
                d.loc[sel, "p_holm"] = np.maximum(run, np.minimum(1.0, d.loc[sel, "p"] * (m - k)))
        else:
            d.loc[idx, "p_holm"] = K.holm(d.loc[idx, "p"].to_numpy())
    ex_idx = d.tier == X
    d.loc[ex_idx, "q_bh_exploratory"] = bh(d.loc[ex_idx, "p"])
    d.round(5).to_csv(f"{OUT}/multiplicity.csv", index=False)

    lines = ["Multiple-comparison plan: Holm within families; mixed-model tests use participant-bootstrap p.", ""]
    for (tier, fam), g in d.groupby(["tier", "family"], sort=False):
        lines.append(f"{tier} | {fam} ({len(g)} tests)")
        for r in g.itertuples():
            q = f"  BH q {r.q_bh_exploratory:.4f}" if pd.notna(r.q_bh_exploratory) else ""
            lines.append(f"   {r.test:<70} p {r.p:.4f}  Holm {r.p_holm:.4f}{q}")
        lines.append("")
    e = d[ex_idx]
    lines.append(f"Exploratory: {len(e)} tests, {(e.p < .05).sum()} with p < 0.05, {(e.p_holm < .05).sum()} after Holm "
                 f"within families, {(e.q_bh_exploratory < .05).sum()} with BH q < 0.05 across all exploratory tests.")
    lost = e[(e.p < .05) & (e.p_holm >= .05)]
    lines.append("Significant before but not after Holm: " + "; ".join(lost.test))
    open(f"{OUT}/multiplicity.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
