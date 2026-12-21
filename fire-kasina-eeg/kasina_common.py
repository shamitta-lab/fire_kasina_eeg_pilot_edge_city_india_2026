"""
kasina_common.py - shared constants, statistics and figure style for the fire kasina analyses.
Imported by 03_main_analyses.py ... 14_multiplicity.py (keep it in the same folder).

Statistics use established packages wherever one exists:
    paired t-test, Bayes factor, Wilcoxon, TOST, repeated-measures correlation -> pingouin
    sign-flip permutation test, bootstrap CIs, Spearman                         -> scipy.stats
    Holm and Benjamini-Hochberg corrections, mixed models                       -> statsmodels
The participant (cluster) bootstrap for mixed-model coefficients has no package equivalent for
statsmodels MixedLM and is implemented in boot_mixed() below.

Data location: set the environment variable KASINA_DATA to the folder that holds the participant
folders (sub*_*/), or run the scripts from that folder.
"""
from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats
from statsmodels.stats.multitest import multipletests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("KASINA_DATA", CODE))
FEAT = os.path.join(ROOT, "features")
RESULTS = os.path.join(ROOT, "results")

# --- outcome definitions ----------------------------------------------------------
# PRIMARY (Substack, 18 Oct 2026): periodic posterior alpha, FOOOF, individual alpha
# frequency +-2 Hz; posterior region = O1, Oz, O2, PO7, PO8 (final montage; the post named
# Oz, PO7, PO8, Pz, kept as a sensitivity check).
PRIMARY = "post_alpha_per_iaf"
ROBUSTNESS = {  # column: label
    "post_alpha_per_iaf": "Periodic alpha, IAF ±2 Hz, FOOOF (primary)",
    "post_alpha_irasa_iaf": "Periodic alpha, IAF ±2 Hz (IRASA)",
    "post_alpha_log10_iaf": "Band power, IAF ±2 Hz (Welch)",
    "post_alpha_per_813": "Periodic alpha, 8–13 Hz (FOOOF)",
    "pre_alpha_per_iaf": "Periodic alpha, IAF ±2 Hz, Oz/PO7/PO8/Pz (Substack set)",
    "post_alpha_per_iaf_eyeclean": "Primary, eye-event epochs removed (eyes closed)",
}
EXCLUDE_SENS = ["sub09", "sub22"]          # earlier protocol / cropped nimitta
NO_VIVIDNESS = ["sub09"]                   # rated absorption, not vividness
NO_FADE_TIME = ["sub22"]                   # did not signal nimitta offset

COND_ORDER = ["rest_open", "rest_closed", "bodyscan", "candle", "nimitta"]
LABEL = {"rest_closed": "Eyes-closed rest", "rest_open": "Eyes-open rest", "bodyscan": "Body scan",
         "candle": "Candle gaze", "nimitta": "Nimitta"}
SHORT = {"rest_closed": "EC rest", "rest_open": "EO rest", "bodyscan": "Body scan",
         "candle": "Candle", "nimitta": "Nimitta"}
TICK = {"rest_closed": "EC\nrest", "rest_open": "EO\nrest", "bodyscan": "Body\nscan",
        "candle": "Candle\ngaze", "nimitta": "Nimitta"}
# Colour = identity. Rests are neutral ink (solid = eyes closed, dashed = eyes open); the three
# task conditions use the first three slots of the validated categorical palette (all-pairs pass).
INK, INK2, MUTED, GRID = "#1a1a1a", "#52514e", "#9a9893", "#e6e5e1"
COLOR = {"rest_closed": INK, "rest_open": INK, "bodyscan": "#1baf7a", "candle": "#2a78d6", "nimitta": "#eb6834"}
LSTYLE = {"rest_closed": "-", "rest_open": (0, (3, 2)), "bodyscan": "-", "candle": "-", "nimitta": "-"}

MM = 1 / 25.4
SINGLE, ONE_HALF, DOUBLE = 88 * MM, 120 * MM, 180 * MM   # print widths

# Text sizes follow the OUP figure guidance as far as multi-panel layouts allow: Open Sans (one of the
# fonts OUP recommends; bundled in fonts/), no text smaller than 7 pt at print size.
TEXT_SCALE = 1.25      # all sizes below were designed at 1.0; 1.25 gives 7-9 pt at print width
HEIGHT_SCALE = 1.18    # figures grow in height so the larger text fits


def fs(size):
    """Font size at print scale (never below 7 pt)."""
    return max(7.0, round(size * TEXT_SCALE, 2))


def size(width, height):
    return (width, height * HEIGHT_SCALE)


def setup_style():
    fdir = os.path.join(CODE, "fonts")
    if os.path.isdir(fdir):
        for f in os.listdir(fdir):
            if f.lower().endswith(".ttf"):
                font_manager.fontManager.addfont(os.path.join(fdir, f))
    fams = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Open Sans", "Source Sans 3", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
                   if f in fams), "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": fs(7), "axes.titlesize": fs(7.5), "axes.labelsize": fs(7),
        "xtick.labelsize": fs(6.5), "ytick.labelsize": fs(6.5), "legend.fontsize": fs(6.5),
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
        "text.color": INK, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def panel(ax, letter, x=-0.30, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fs(9), fontweight="bold", va="bottom", ha="left")


def save(fig, outdir, name):
    """PDF (vector), PNG and LZW-compressed TIFF at 600 dpi (OUP accepts TIFF, EPS and PDF)."""
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    fig.savefig(os.path.join(outdir, f"{name}.png"))
    fig.savefig(os.path.join(outdir, f"{name}.tif"), pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def outdir(section):
    d = os.path.join(RESULTS, section)
    os.makedirs(d, exist_ok=True)
    return d


def load(name):
    df = pd.read_csv(os.path.join(FEAT, name))
    return df[~df["exclude"].astype(bool)].copy() if "exclude" in df else df


def fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _num(x):
    if x >= 1000:
        e = int(np.floor(np.log10(x)))
        return f"{x / 10 ** e:.1f}$\\times$10$^{{{e}}}$"
    return f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def fmt_bf(bf10):
    return f"BF$_{{10}}$ = {_num(bf10)}" if bf10 >= 1 else f"BF$_{{01}}$ = {_num(1 / bf10)}"


# --- statistics ---------------------------------------------------------------------
def signflip_p(d):
    """Exact two-sided sign-flip permutation p for the mean of paired differences (scipy)."""
    d = np.asarray(d, float)
    res = stats.permutation_test((d,), np.mean, permutation_type="samples", n_resamples=np.inf,
                                 alternative="two-sided", vectorized=True, axis=-1)
    return float(res.pvalue)


def paired(a, b, bound_dz=0.5):
    """Paired comparison a - b: t-test with 95% CI (scipy), JZS Bayes factor (pingouin; Cauchy prior
    r = 0.707), Wilcoxon signed-rank test with matched-pairs rank-biserial r (pingouin), exact sign-flip
    permutation test (scipy), and equivalence test (pingouin TOST) against +-bound_dz standard deviations
    of the differences. d_z = mean difference / SD of the differences."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    tt = stats.ttest_rel(a, b)
    ci = tt.confidence_interval(0.95)
    t = float(tt.statistic)
    bf10 = float(pg.bayesfactor_ttest(t, n, paired=True, r=0.707))
    w = pg.wilcoxon(a, b).iloc[0]
    bound = bound_dz * d.std(ddof=1)
    p_tost = float(pg.tost(a, b, bound=bound, paired=True)["pval"].iloc[0])
    return dict(n=n, mean_a=a.mean(), mean_b=b.mean(), diff=d.mean(), ci_low=float(ci.low), ci_high=float(ci.high),
                t=t, p_t=float(tt.pvalue), dz=d.mean() / d.std(ddof=1), p_wilcoxon=float(w["p-val"]),
                rank_biserial=float(w["RBC"]), p_perm=signflip_p(d),
                bf10=bf10, bf01=1 / bf10, equiv_bound=bound, p_tost=p_tost, n_a_gt_b=int((d > 0).sum()))


def holm(p):
    """Holm (1979) step-down adjusted p-values (statsmodels)."""
    return multipletests(np.asarray(p, float), method="holm")[1]


def bh(p):
    """Benjamini-Hochberg adjusted p-values (statsmodels)."""
    return multipletests(np.asarray(p, float), method="fdr_bh")[1]


def rmcorr(df, x, y, subject="participant"):
    """Repeated-measures correlation (Bakdash & Marusich, 2017) via pingouin.rm_corr; 95% CI from
    pingouin.compute_esci (Fisher z) at full precision. Participants with fewer than two complete rounds
    are dropped first."""
    d = df.dropna(subset=[x, y]).copy()
    d = d[d.groupby(subject)[x].transform("count") >= 2]
    r = pg.rm_corr(data=d, x=x, y=y, subject=subject).iloc[0]
    ci = pg.compute_esci(stat=float(r["r"]), nx=int(r["dof"]) + 2, eftype="pearson", decimals=6)
    return dict(r=float(r["r"]), ci_low=float(ci[0]), ci_high=float(ci[1]), p=float(r["pval"]),
                n_rounds=len(d), n=d[subject].nunique(), dof=int(r["dof"]))


_T0 = __import__("time").time()


class BootIncomplete(RuntimeError):
    """Raised when KASINA_BOOT_BUDGET seconds are used up; rerun the script to continue from the cache."""


def boot_mixed(fit, data, terms, group="participant", n_boot=2000, seed=0):
    """Participant (cluster) bootstrap for mixed-model coefficients.

    fit(df) -> fitted statsmodels result. Participants are resampled with replacement; a participant drawn
    twice enters as two separate groups. Returns {term: dict(est, ci_low, ci_high, p_wald, p_boot, n_ok)}:
    percentile 95% CI and two-sided bootstrap p = 2 * min(P(b <= 0), P(b >= 0)), bounded below by
    1 / (n_ok + 1). The point estimate is from the original fit. Resamples that fail to converge are dropped.
    Optional: KASINA_BOOT_CACHE (folder) keeps finished resamples, and KASINA_BOOT_BUDGET (seconds per process)
    stops early with BootIncomplete, so long runs can be split over several calls with identical results.
    """
    import hashlib
    import time
    import warnings
    n_boot = int(os.environ.get("KASINA_NBOOT", n_boot))  # override for quick test runs only
    base = fit(data)
    ids = data[group].unique()
    rng = np.random.default_rng(seed)
    picks = rng.choice(ids, size=(n_boot, len(ids)), replace=True)
    parts = {g: data[data[group] == g] for g in ids}
    key = hashlib.sha1((repr(list(terms)) + repr(np.round(base.params.to_numpy(), 10).tolist()) + str(len(data))
                        + str(n_boot) + str(seed)).encode()).hexdigest()[:16]
    cache_dir = os.environ.get("KASINA_BOOT_CACHE")
    cache = os.path.join(cache_dir, f"boot_{key}.npy") if cache_dir else None
    draws = np.full((n_boot, len(terms)), np.nan)
    done = 0
    if cache and os.path.exists(cache):
        z = np.load(cache)
        draws[: len(z)] = z
        done = len(z)
    budget = float(os.environ.get("KASINA_BOOT_BUDGET", "inf"))
    for i in range(done, n_boot):
        if time.time() - _T0 > budget:
            if cache:
                os.makedirs(cache_dir, exist_ok=True)
                np.save(cache, draws[:i])
            raise BootIncomplete(f"bootstrap {key}: {i}/{n_boot} resamples done")
        bd = pd.concat([parts[g].assign(**{group: f"{g}#{k}"}) for k, g in enumerate(picks[i])], ignore_index=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = fit(bd)
            vals = [float(r.params[t]) for t in terms]
            if np.all(np.isfinite(vals)):
                draws[i] = vals
        except Exception:
            pass
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache, draws)
    out = {}
    for j, t in enumerate(terms):
        b = draws[:, j][np.isfinite(draws[:, j])]
        n_ok = len(b)
        p = 2 * min((b <= 0).mean(), (b >= 0).mean()) if n_ok else np.nan
        out[t] = dict(est=float(base.params[t]), ci_low=float(np.percentile(b, 2.5)) if n_ok else np.nan,
                      ci_high=float(np.percentile(b, 97.5)) if n_ok else np.nan,
                      p_wald=float(base.pvalues[t]), p_boot=float(max(min(p, 1.0), 1 / (n_ok + 1))) if n_ok else np.nan,
                      n_ok=n_ok)
    return out


def fmt_boot(b):
    p = b["p_boot"]
    ps = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    return f"participant bootstrap [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}], {ps} ({b['n_ok']} resamples)"


def contrast_table(cd, contrasts, outcome, family_col="family"):
    """contrasts: list of (a, b, family). Holm within each family (except 'check')."""
    wide = cd.pivot_table(index="participant", columns="condition", values=outcome)
    rows = []
    for a, b, fam in contrasts:
        pair = wide[[a, b]].dropna()
        rows.append(dict(outcome=outcome, contrast=f"{a} - {b}", a=a, b=b, **{family_col: fam},
                         **paired(pair[a], pair[b])))
    df = pd.DataFrame(rows)
    for col in ("p_t", "p_wilcoxon", "p_perm"):
        df[f"{col}_holm"] = np.nan
        for fam, g in df.groupby(family_col):
            if fam != "check" and len(g) > 1:
                df.loc[g.index, f"{col}_holm"] = holm(g[col].to_numpy())
            else:
                df.loc[g.index, f"{col}_holm"] = g[col]
    return df


def bootstrap_spearman(x, y, n_boot=5000, seed=0):
    """Spearman rho with a percentile bootstrap 95% CI over participants (scipy.stats.bootstrap)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = stats.spearmanr(x, y)[0]
    res = stats.bootstrap((x, y), lambda a, b: stats.spearmanr(a, b)[0], paired=True, vectorized=False,
                          n_resamples=n_boot, method="percentile", random_state=np.random.default_rng(seed))
    return rho, float(res.confidence_interval.low), float(res.confidence_interval.high)


# --- plotting helpers ---------------------------------------------------------------
def paired_dots(ax, wide, conds, ylabel, jitter=0.0, violin=False, split=None, gap=0.6):
    """Per-participant values connected across conditions (grey) + mean +- 95 % CI.
    violin=True adds a half violin (Gaussian KDE, Scott bandwidth, cut at the data range) to the
    left of each condition's points. split=k leaves a gap after the first k conditions and breaks
    the participant and mean lines there."""
    xs = np.arange(len(conds), dtype=float)
    if split:
        xs[split:] += gap
    groups = [np.arange(split), np.arange(split, len(conds))] if split else [np.arange(len(conds))]
    sub = wide[conds].dropna()
    if violin:
        for i, c in enumerate(conds):
            v = sub[c].to_numpy()
            grid = np.linspace(v.min(), v.max(), 200)
            dens = stats.gaussian_kde(v)(grid)
            w = 0.30 * dens / dens.max()
            x0 = xs[i] - 0.07
            ax.fill_betweenx(grid, x0 - w, x0, color=COLOR[c], alpha=0.22, lw=0, zorder=0)
            ax.plot(x0 - w, grid, color=COLOR[c], lw=0.5, alpha=0.8, zorder=0)
    for _, row in sub.iterrows():
        vals = row.values
        for g in groups:
            ax.plot(xs[g], vals[g], "-", color=MUTED, lw=0.45, alpha=0.6, zorder=1)
    for i, c in enumerate(conds):
        v = sub[c].to_numpy()
        ax.scatter(np.full(len(v), xs[i]), v, s=7, color=COLOR[c], edgecolor="white", linewidth=0.3, zorder=2)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ci = stats.t.ppf(0.975, len(v) - 1) * se
        ax.errorbar(xs[i] + 0.22, m, yerr=ci, fmt="o", color=INK, ms=3.5, capsize=0, lw=1, zorder=3)
    means = sub.mean().values
    for g in groups:
        ax.plot(xs[g] + 0.22, means[g], "-", color=INK, lw=0.8, zorder=3)
    ax.set_xticks(xs, [TICK[c] for c in conds])
    ax.set_xlim(xs[0] - (0.5 if violin else 0.4), xs[-1] + 0.55)
    ax.set_ylabel(ylabel)
    return len(sub)


def forest(ax, df, labels, xlabel, annotate=True, equiv=None):
    """df rows in plotting order (top to bottom): needs diff, ci_low, ci_high, dz, p, bf10."""
    ys = np.arange(len(df))[::-1]
    ax.axvline(0, color=MUTED, lw=0.6, zorder=0)
    if equiv is not None:
        y0, b = equiv
        ax.fill_betweenx([y0 - 0.35, y0 + 0.35], -b, b, color=GRID, lw=0, zorder=0)
    for y, (_, r) in zip(ys, df.iterrows()):
        ax.plot([r.ci_low, r.ci_high], [y, y], color=INK, lw=1.0, solid_capstyle="butt")
        ax.plot(r["diff"], y, "o", color=INK, ms=3.8, mec="white", mew=0.4)
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.6, len(df) - 0.4)
    if annotate:
        cols = [(1.04, "d$_z$"), (1.21, "p"), (1.40, "Bayes factor")]
        for x, h in cols:
            ax.text(x, len(df) - 0.45, h, transform=ax.get_yaxis_transform(), fontsize=fs(6), color=INK2,
                    va="bottom", ha="left")
        for y, (_, r) in zip(ys, df.iterrows()):
            p = r.get("p_show", r.get("p_t"))
            ptxt = "<0.001" if p < 0.001 else f"{p:.3f}"
            for (x, _), txt in zip(cols, [f"{r.dz:+.2f}".replace("-", "−"), ptxt, fmt_bf(r.bf10)]):
                ax.text(x, y, txt, transform=ax.get_yaxis_transform(), fontsize=fs(6), va="center", ha="left", color=INK)
