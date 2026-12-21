#!/usr/bin/env python3
"""
13_phenomenology.py - DESCRIPTIVE (post hoc): what participants reported seeing.

Input   phenomenology/phenomenology_codes.csv  (one row per coded instance: participant, code). The authors'
        private copy, phenomenology_coding_long.csv, adds the verbatim excerpt behind each code; transcripts
        and excerpts are not public. Either file gives the same counts.
A code counts if the feature is mentioned at least once in the spoken post-session report
(all rounds pooled). Counts are among the 18 participants who saw a nimitta. Absence of a
mention does not mean absence of the experience; the prompt asked about colour, shape,
flickering and change over time. No inferential tests and no link to the EEG.
Drawings phenomenology/drawings/subXX.png: tablet drawings of the nimitta (8 participants; drawings were
        introduced partway through data collection), cropped to the drawn area, file names pseudonymised,
        one signature cropped out. Shown as a grid without any processing of colour or brightness.
Outputs results/10_phenomenology/: phenomenology_counts.csv, phenomenology_wide.csv,
        phenomenology.txt, fig7_phenomenology.pdf/.png, figS9_drawings.pdf/.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import kasina_common as K

OUT = K.outdir("10_phenomenology")
CODING = os.path.join(K.ROOT, "phenomenology", "phenomenology_coding_long.csv")
if not os.path.exists(CODING):
    CODING = os.path.join(K.ROOT, "phenomenology", "phenomenology_codes.csv")
if not os.path.exists(CODING):
    CODING = os.path.join(K.CODE, "phenomenology", "phenomenology_codes.csv")

COLOURS = [  # code, label, swatch
    ("col_red", "Red", "#c8102e"), ("col_orange", "Orange", "#f28c28"), ("col_yellow", "Yellow / gold", "#f2c811"),
    ("col_green", "Green", "#2e9e4f"), ("col_blue", "Blue", "#2a62c9"), ("col_purple", "Purple", "#7b3fa0"),
    ("col_white", "White", "#ffffff"), ("col_black", "Black / dark", "#1a1a1a"),
]
FEATURES = [  # group, code, label
    ("Colour", "any_hue", "Named a hue"),
    ("Colour", "colour_change", "Colour changed"),
    ("Colour", "dark_or_inverted", "Turned dark or inverted"),
    ("Form", "shape_flame_oval_drop", "Flame, oval or drop shape"),
    ("Form", "shape_round_dot", "Round or dot"),
    ("Form", "shape_other", "Other shape"),
    ("Form", "shape_change", "Shape changed"),
    ("Form", "surround", "Aura, glow, rings or outline"),
    ("Motion", "drift", "Drifted or moved"),
    ("Motion", "flicker", "Flickered or wobbled"),
    ("Motion", "rotation", "Rotated or swirled"),
    ("Time course", "brighten", "Brightened, at onset or with focus"),
    ("Time course", "shrink", "Shrank"),
    ("Time course", "grow", "Grew or came closer"),
    ("Time course", "intermittent", "Disappeared and returned"),
    ("Time course", "gradual_fade", "Faded gradually into the dark"),
    ("Other", "attention_effect", "Attention or effort changed it"),
    ("Other", "other_imagery", "Other imagery"),
]


def main():
    K.setup_style()
    long = pd.read_csv(CODING)
    seen = sorted(set(long.participant) - set(long.loc[long.code == "no_nimitta", "participant"]))
    n = len(seen)
    wide = (long.assign(v=1).pivot_table(index="participant", columns="code", values="v", aggfunc="max")
            .reindex(seen).fillna(0).astype(int))
    hues = [c for c, _, _ in COLOURS if c != "col_black"]
    wide["any_hue"] = (wide.reindex(columns=hues, fill_value=0).sum(axis=1) > 0).astype(int)
    wide.to_csv(os.path.join(OUT, "phenomenology_wide.csv"))

    rows = []
    for c, lab, _ in COLOURS:
        rows.append(("Colour named", c, lab))
    rows += [(g, c, lab) for g, c, lab in FEATURES]
    tab = []
    for g, c, lab in rows:
        col = wide[c] if c in wide else pd.Series(0, index=wide.index)
        who = list(col[col == 1].index)
        tab.append({"group": g, "code": c, "label": lab, "n": len(who), "of": n,
                    "percent": round(100 * len(who) / n), "participants": " ".join(who)})
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(OUT, "phenomenology_counts.csv"), index=False)

    cool = wide.reindex(columns=["col_green", "col_blue", "col_purple"], fill_value=0).sum(axis=1) > 0
    prompted = sorted(long.loc[long.code == "colour_prompted", "participant"])
    lines = [f"Spoken reports coded: {long.participant.nunique()} participants; nimitta seen by {n} "
             f"(no nimitta: {', '.join(sorted(set(long.participant) - set(seen)))}).",
             f"Coded instances: {len(long)}. Colour asked about directly by the researcher: {', '.join(prompted)}.",
             f"Green, blue or purple named by {int(cool.sum())}/{n}.", ""]
    for _, r in tab.iterrows():
        lines.append(f"  {r.group:13s} {r.label:38s} {r.n:2d}/{r.of}  ({r.percent:3d}%)  {r.participants}")
    open(os.path.join(OUT, "phenomenology.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------- figure ----------------
    fig, (a, b) = plt.subplots(1, 2, figsize=K.size(K.DOUBLE, 82 * K.MM), gridspec_kw={"width_ratios": [1, 1.55]})
    ct = tab[tab.group == "Colour named"].reset_index(drop=True)
    y = range(len(ct))[::-1]
    for yi, (_, r), (_, _, sw) in zip(y, ct.iterrows(), COLOURS):
        a.barh(yi, r.n, color=sw, edgecolor=K.INK2, linewidth=0.5, height=0.7)
        a.text(r.n + 0.3, yi, str(r.n), va="center", fontsize=K.fs(6.5), color=K.INK2)
    a.set_yticks(list(y)); a.set_yticklabels(ct.label)
    a.set_xlim(0, n); a.set_xticks(range(0, n + 1, 5)); a.set_xlabel(f"Participants (of {n})")
    a.set_title("Colours named")
    K.panel(a, "A", x=-0.42)

    ft = tab[tab.group != "Colour named"].reset_index(drop=True)
    ypos, ylabels, yy, prev = [], [], 0, None
    for _, r in ft.iterrows():
        if r.group != prev:
            yy += 1.0
        ypos.append(yy); ylabels.append(r.label); prev = r.group; yy += 1
    ypos = [max(ypos) - v for v in ypos]
    b.barh(ypos, ft.n, color=K.MUTED, height=0.7)
    for yi, v in zip(ypos, ft.n):
        b.text(v + 0.3, yi, str(v), va="center", fontsize=K.fs(6.5), color=K.INK2)
    b.set_yticks(ypos); b.set_yticklabels(ylabels)
    b.set_ylim(min(ypos) - 0.7, max(ypos) + 1.3)
    b.set_xlim(0, n); b.set_xticks(range(0, n + 1, 5)); b.set_xlabel(f"Participants (of {n})")
    for g in ft.group.unique():
        ys = [p for p, gg in zip(ypos, ft.group) if gg == g]
        b.text(n, max(ys) + 0.75, g, ha="right", va="center", fontsize=K.fs(6.5), color=K.INK2, style="italic")
    b.set_title("Features mentioned")
    K.panel(b, "B", x=-0.62)
    fig.subplots_adjust(wspace=0.9)
    K.save(fig, OUT, "fig7_phenomenology")
    drawings()


def drawings():
    import glob
    from PIL import Image
    files = sorted(glob.glob(os.path.join(K.ROOT, "phenomenology", "drawings", "sub*.png")))
    if not files:
        return
    ncol = 4
    nrow = int(np.ceil(len(files) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=K.size(K.DOUBLE, nrow * 37 * K.MM))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, f in zip(np.ravel(axes), files):
        ax.imshow(Image.open(f).convert("RGB"))
        ax.set_title(os.path.basename(f)[:-4], fontsize=K.fs(7), pad=2)
    fig.subplots_adjust(wspace=0.04, hspace=0.18, left=0.01, right=0.99, top=0.95, bottom=0.01)
    K.save(fig, OUT, "figS9_drawings")


if __name__ == "__main__":
    main()
