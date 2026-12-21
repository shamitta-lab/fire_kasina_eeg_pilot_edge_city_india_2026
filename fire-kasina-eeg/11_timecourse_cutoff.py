#!/usr/bin/env python3
"""
11_timecourse_cutoff.py - EXPLORATORY (post hoc): when does the early nimitta dip level off?

The nimitta time course shows a deep dip in roughly the first minute that then levels off. This script
estimates that point from the data instead of picking a round number, then repeats H1 on the
nimitta data after it.

Fit data  per-epoch alpha (4-s epochs, kept, sub18 excluded) from eye closure to FIT_MAX_S, where most
          rounds still contribute. Outcome: periodic alpha (per-epoch FOOOF, IAF +-2 Hz, the primary
          measure); Welch log10 band power as a check. Time = epoch centre after the logged eye closure.
Model 1   exponential decay to a plateau:  y = b[round] + A * exp(-t / tau)
          b[round] = a separate plateau for every participant x round (absorbs person and round
          differences); A = size of the extra early dip; tau = time constant.  For a given tau the
          model is linear, so tau is found by profiling the residual sum of squares over a grid.
          Levelling-off point t95 = 3 * tau (95 % of the extra dip gone).
Model 2   two straight lines (check):  y = b[round] + s * min(t - c, 0); c = breakpoint, grid-profiled.
CIs       participant bootstrap (2,000 resamples of participants, with replacement).
H1 late   periodic alpha from nimitta epochs after the cutoff (FOOOF on the mean spectrum, as the primary
          outcome; >= 5 epochs needed), vs eyes-closed rest and body scan, at
          (a) leave-one-out cutoffs: each participant's cutoff estimated from the other participants;
          (b) the full-sample t95 and the ends of its 95 % CI.
Outputs   results/8_timecourse_cutoff/: cutoff_fits.csv, cutoff_bootstrap.csv, late_h1_by_cutoff.csv,
          loo_cutoffs.csv, nimitta_after_cutoff.csv (read by 03_main_analyses.py for Figure S1),
          timecourse_cutoff.txt, figS8_timecourse_cutoff.pdf/.png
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

OUT = K.outdir("8_timecourse_cutoff")
CLEAN = os.path.join(K.ROOT, "clean")
FIT_MAX_S = 150.0
TAU_GRID = np.arange(2.0, 120.01, 0.5)
C_GRID = np.arange(8.0, 140.01, 1.0)
N_BOOT = 2000
MIN_LATE_EPOCHS = 5
NO_NIMITTA = ["sub18"]
LINES = []


def log(s=""):
    print(s)
    LINES.append(s)


def design_ids(df):
    return pd.factorize(df.participant + "_" + df["round"].astype(int).astype(str))[0]


def profile_exp(t, y, g):
    """Return tau grid SSE and best (tau, A) for y = b[g] + A exp(-t/tau)."""
    ng = g.max() + 1
    # remove group means from y and regressor -> fixed effects by within transformation
    cnt = np.bincount(g, minlength=ng)
    ym = np.bincount(g, weights=y, minlength=ng) / cnt
    yc = y - ym[g]
    sse = np.empty(len(TAU_GRID))
    amp = np.empty(len(TAU_GRID))
    for k, tau in enumerate(TAU_GRID):
        x = np.exp(-t / tau)
        xc = x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
        den = (xc * xc).sum()
        a = (xc * yc).sum() / den if den > 0 else 0.0
        sse[k] = ((yc - a * xc) ** 2).sum()
        amp[k] = a
    k = int(np.argmin(sse))
    return TAU_GRID[k], amp[k], sse


def profile_hinge(t, y, g):
    ng = g.max() + 1
    cnt = np.bincount(g, minlength=ng)
    yc = y - (np.bincount(g, weights=y, minlength=ng) / cnt)[g]
    best = (np.inf, None, None)
    for c in C_GRID:
        x = np.minimum(t - c, 0.0)
        xc = x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
        den = (xc * xc).sum()
        if den <= 0:
            continue
        s = (xc * yc).sum() / den
        sse = ((yc - s * xc) ** 2).sum()
        if sse < best[0]:
            best = (sse, c, s)
    return best[1], best[2]


def fit_all(d, col):
    return _fit_arrays(d.t.to_numpy(), d[col].to_numpy(), design_ids(d))


def _fit_arrays(t, y, g):
    tau, a, _ = profile_exp(t, y, g)
    c, s = profile_hinge(t, y, g)
    return dict(tau=tau, t95=3 * tau, A=a, c=c, slope=s)


def boot(d, col, rng):
    """Participant bootstrap; a participant drawn twice enters as two separate participants."""
    subs = d.participant.unique()
    per = {}
    for s in subs:
        q = d[d.participant == s]
        per[s] = (q.t.to_numpy(), q[col].to_numpy(), pd.factorize(q["round"])[0])
    out = []
    for _ in range(N_BOOT):
        ts, ys, gs, off = [], [], [], 0
        for s in rng.choice(subs, len(subs), replace=True):
            t, y, g = per[s]
            ts.append(t); ys.append(y); gs.append(g + off)
            off += g.max() + 1
        out.append(_fit_arrays(np.concatenate(ts), np.concatenate(ys), np.concatenate(gs)))
    return pd.DataFrame(out)


class LateSpectra:
    """Per-epoch posterior spectra of each participant's nimitta epochs, computed once."""

    def __init__(self, sub):
        z = np.load(os.path.join(CLEAN, f"{sub}_clean_epochs.npz"))
        data, valid, self.names, sfreq = z["data"], z["valid"], list(z["ch_names"]), float(z["sfreq"])
        meta = pd.read_csv(os.path.join(CLEAN, f"{sub}_epochs_meta.csv"))
        kept = meta[meta.kept].sort_values("npz_index").reset_index(drop=True)
        seg = pd.read_csv(os.path.join(CLEAN, f"{sub}_segments.csv"))
        excl = set(seg[(seg.condition == "nimitta") & seg.exclude.astype(str).str.lower().eq("true")]["round"])
        rows = np.flatnonzero(((kept.condition == "nimitta") & ~kept["round"].isin(excl)).to_numpy())
        self.t = (kept.t_in_segment_s.to_numpy() + 2.0)[rows]
        self.rnd = kept["round"].to_numpy()[rows]
        nper = int(FT.WELCH_SEG_S * sfreq)
        self.f, P = welch(data[rows], fs=sfreq, nperseg=nper, noverlap=nper // 2, axis=-1)
        self.Pv = np.where(valid[rows][:, :, None], P, np.nan)

    def periodic_after(self, cutoff, iaf, rnd=None):
        sel = self.t >= cutoff
        if rnd is not None:
            sel = sel & (self.rnd == rnd)
        if sel.sum() < MIN_LATE_EPOCHS:
            return np.nan, int(sel.sum())
        Pm = np.nanmean(self.Pv[sel], axis=0)
        v = np.isfinite(Pm).all(axis=1)
        psd = FT.region_psd(np.nan_to_num(Pm, nan=1.0), v, self.names, FT.REGIONS["post"])
        fm = FT.fit_fooof(self.f, psd)
        return FT.flat_mean(fm, iaf - FT.IAF_HALF, iaf + FT.IAF_HALF), int(sel.sum())


def main():
    K.setup_style()
    rng = np.random.default_rng(11)
    ep = K.load("all_epochs.csv")
    cd = K.load("all_conditions.csv")
    wide = cd.pivot_table(index="participant", columns="condition", values=K.PRIMARY)
    iaf = ep.groupby("participant")["iaf_hz"].first()

    nim = ep[(ep.condition == "nimitta") & ~ep.exclude.astype(str).str.lower().eq("true")
             & ~ep.participant.isin(NO_NIMITTA)].copy()
    nim["t"] = nim.t_in_segment_s + 2.0                      # epoch centre after logged eye closure
    d = nim[nim.t <= FIT_MAX_S].dropna(subset=[K.PRIMARY, "post_alpha_log10_iaf"]).copy()
    ec_ep = ep[ep.condition == "rest_closed"].groupby("participant")[[K.PRIMARY, "post_alpha_log10_iaf"]].mean()
    log(f"Fit data: {len(d)} epochs, {d.participant.nunique()} participants, "
        f"{d.groupby(['participant', 'round']).ngroups} rounds, t <= {FIT_MAX_S:.0f} s")

    # ---------- fits + bootstrap ----------
    fits, boots = [], {}
    for col, lab in [(K.PRIMARY, "periodic (per-epoch FOOOF)"), ("post_alpha_log10_iaf", "Welch band power")]:
        full = fit_all(d, col)
        b = boot(d, col, rng)
        boots[col] = b
        row = dict(measure=lab, **full)
        for k in ["tau", "t95", "A", "c"]:
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = np.percentile(b[k], [2.5, 97.5])
        edge = float((b.tau >= TAU_GRID.max()).mean())
        row["boot_tau_at_grid_max"] = edge
        log(f"   bootstrap resamples with tau at the grid maximum ({TAU_GRID.max():.0f} s): {100 * edge:.1f}%")
        fits.append(row)
        log(f"\n{lab}: exponential tau = {full['tau']:.1f} s [{row['tau_ci_low']:.1f}, {row['tau_ci_high']:.1f}], "
            f"levels off (t95 = 3 tau) at {full['t95']:.0f} s [{row['t95_ci_low']:.0f}, {row['t95_ci_high']:.0f}], "
            f"extra dip A = {full['A']:+.3f} [{row['A_ci_low']:+.3f}, {row['A_ci_high']:+.3f}]")
        log(f"   two-line check: breakpoint {full['c']:.0f} s [{row['c_ci_low']:.0f}, {row['c_ci_high']:.0f}]")
    fits = pd.DataFrame(fits)
    fits.round(4).to_csv(f"{OUT}/cutoff_fits.csv", index=False)
    pd.concat([b.assign(measure=m) for m, b in boots.items()]).round(4).to_csv(f"{OUT}/cutoff_bootstrap.csv", index=False)
    prim = fits.iloc[0]

    # ---------- leave-one-out cutoffs ----------
    loo = []
    for s in sorted(d.participant.unique()):
        r = fit_all(d[d.participant != s], K.PRIMARY)
        loo.append(dict(participant=s, cutoff=r["t95"], tau=r["tau"], cutoff_bp=r["c"]))
    loo = pd.DataFrame(loo).set_index("participant")
    loo.round(2).to_csv(f"{OUT}/loo_cutoffs.csv")
    log(f"\nLeave-one-out cutoffs (t95, periodic): {loo.cutoff.min():.0f}-{loo.cutoff.max():.0f} s "
        f"(median {loo.cutoff.median():.0f} s); two-line breakpoints {loo.cutoff_bp.min():.0f}-{loo.cutoff_bp.max():.0f} s "
        f"(median {loo.cutoff_bp.median():.0f} s)")

    # ---------- H1 after the cutoff ----------
    subs = sorted(set(d.participant))
    cut_sets = {"leave-one-out": {s: loo.loc[s, "cutoff"] for s in subs},
                "leave-one-out breakpoint": {s: loo.loc[s, "cutoff_bp"] for s in subs},
                f"t95 = {prim.t95:.0f} s": {s: prim.t95 for s in subs},
                f"CI low = {prim.t95_ci_low:.0f} s": {s: prim.t95_ci_low for s in subs},
                f"CI high = {prim.t95_ci_high:.0f} s": {s: prim.t95_ci_high for s in subs}}
    spectra = {s: LateSpectra(s) for s in subs}
    res, late_store = [], {}
    for name, cuts in cut_sets.items():
        vals = {s: spectra[s].periodic_after(cuts[s], iaf[s]) for s in subs}
        lv = pd.Series({s: v for s, (v, n) in vals.items()}).dropna()
        late_store[name] = (lv, cuts, {s: n for s, (v, n) in vals.items()})
        long = pd.concat([pd.DataFrame({"participant": lv.index, "condition": "late", "val": lv.to_numpy()}),
                          pd.DataFrame({"participant": wide.index, "condition": "rest_closed", "val": wide["rest_closed"].to_numpy()}),
                          pd.DataFrame({"participant": wide.index, "condition": "bodyscan", "val": wide["bodyscan"].to_numpy()})])
        t = K.contrast_table(long, [("late", "rest_closed", "x"), ("late", "bodyscan", "y")], "val")
        for _, r in t.iterrows():
            res.append(dict(cutoff=name, contrast=r.contrast.replace("late", "nimitta after cutoff"), n=r.n,
                            diff=r["diff"], ci_low=r.ci_low, ci_high=r.ci_high, dz=r.dz, p=r.p_t, bf10=r.bf10,
                            n_lower=int(r.n - r.n_a_gt_b)))
    res = pd.DataFrame(res)
    res.round(5).to_csv(f"{OUT}/late_h1_by_cutoff.csv", index=False)
    log("\nH1 with nimitta data after the cutoff only (periodic alpha, FOOOF on mean spectrum)")
    for _, r in res.iterrows():
        log(f"  {r.cutoff:<18} {r.contrast:<34} n={int(r.n)} {r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] "
            f"d_z {r.dz:+.2f} p {r.p:.4f} BF10 {r.bf10:.3g} lower in {r.n_lower}/{int(r.n)}")

    lv, cuts, ns = late_store["leave-one-out"]
    pd.DataFrame({"participant": list(cuts), "cutoff_s": [cuts[s] for s in cuts],
                  "n_epochs_after": [ns[s] for s in cuts],
                  "nimitta_after_cutoff": [lv.get(s, np.nan) for s in cuts]}).round(5).to_csv(
        f"{OUT}/nimitta_after_cutoff.csv", index=False)
    with open(f"{OUT}/timecourse_cutoff.txt", "w") as fh:
        fh.write("\n".join(LINES))

    # ---------- Figure S8 ----------
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=K.size(K.DOUBLE, 64 * K.MM), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.95))
    # A: binned data relative to EC rest, with fitted curves
    dd = d.copy()
    dd["rel"] = dd[K.PRIMARY] - dd.participant.map(ec_ep[K.PRIMARY])
    dd["bin"] = (dd.t // 8) * 8 + 4
    per = dd.groupby(["participant", "bin"]).rel.mean().reset_index()
    agg = per.groupby("bin").rel.agg(["mean", "std", "count"])
    agg = agg[agg["count"] >= 8]
    se = agg["std"] / np.sqrt(agg["count"])
    a.axvspan(prim.t95_ci_low, prim.t95_ci_high, color=K.GRID, lw=0, zorder=0)
    a.axvline(prim.t95, color=K.INK2, lw=0.8, ls="--", zorder=1)
    a.errorbar(agg.index, agg["mean"], yerr=se, fmt="o", ms=2.8, color=K.COLOR["nimitta"], lw=0.8, capsize=0, zorder=3,
               label="Data (8-s bins, mean $\\pm$ SEM)")
    # curves: plateau level = mean residual offset so the curve sits on the data
    tt = np.linspace(4, FIT_MAX_S, 300)
    plateau = (dd.rel - prim.A * np.exp(-dd.t / prim.tau)).groupby(dd.participant).mean().mean()
    a.plot(tt, plateau + prim.A * np.exp(-tt / prim.tau), color=K.INK, lw=1.1, zorder=2, label="Exponential fit")
    hinge_plateau = (dd.rel - prim.slope * np.minimum(dd.t - prim.c, 0)).groupby(dd.participant).mean().mean()
    a.plot(tt, hinge_plateau + prim.slope * np.minimum(tt - prim.c, 0), color=K.INK2, lw=0.9, ls=(0, (3, 1.5)),
           zorder=2, label="Two-line fit (check)")
    a.axhline(0, color=K.MUTED, lw=0.5)
    a.text(prim.t95 + 2, a.get_ylim()[1], f"levels off at {prim.t95:.0f} s\n(95% CI {prim.t95_ci_low:.0f}$-${prim.t95_ci_high:.0f} s)",
           va="top", fontsize=K.fs(5.6), color=K.INK2)
    a.set(xlim=(0, FIT_MAX_S), xlabel="Time since eye closure (s)",
          ylabel="Periodic alpha minus EC rest\n(log$_{10}$, per-epoch FOOOF)")
    a.legend(loc="lower right", fontsize=K.fs(5.6), handlelength=1.8)
    a.set_title(f"Nimitta time course (n = {d.participant.nunique()})")
    K.panel(a, "A", x=-0.17)
    # B: H1 estimate (nimitta - EC rest) for each cutoff
    order = ["leave-one-out", "leave-one-out breakpoint", f"CI low = {prim.t95_ci_low:.0f} s", f"t95 = {prim.t95:.0f} s", f"CI high = {prim.t95_ci_high:.0f} s"]
    h1 = res[res.contrast.str.endswith("rest_closed")].set_index("cutoff").loc[order]
    ys = np.arange(len(order))[::-1]
    b.errorbar(h1["diff"], ys, xerr=[h1["diff"] - h1.ci_low, h1.ci_high - h1["diff"]], fmt="o", color=K.INK, ms=3.5,
               lw=1, capsize=0)
    b.axvline(0, color=K.MUTED, lw=0.6)
    labels = [f"{o.replace('leave-one-out breakpoint', 'Leave-one-out, breakpoint').replace('leave-one-out', 'Leave-one-out, 95%')}\n(n = {int(h1.loc[o, 'n'])})" for o in order]
    b.set(yticks=ys, yticklabels=labels, xlabel="Nimitta after cutoff minus EC rest\n(periodic alpha, log$_{10}$, 95% CI)")
    for y_, (_, r) in zip(ys, h1.iterrows()):
        b.text(0.98, y_, f"d$_z$ {r.dz:+.2f}".replace("-", "−"), transform=b.get_yaxis_transform(), ha="right",
               va="center", fontsize=K.fs(5.8))
    b.set_xlim(right=0.16)
    b.set_title("H1 after the cutoff")
    K.panel(b, "B", x=-0.95)
    K.save(fig, OUT, "figS6_timecourse_cutoff")


if __name__ == "__main__":
    main()
