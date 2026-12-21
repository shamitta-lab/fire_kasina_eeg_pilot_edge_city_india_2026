#!/usr/bin/env python3
"""
00_design_figure.py - Figure 1: session design, one kasina round, and the electrode montage.

Needs no data. Electrode positions come from MNE-Python's standard 10-20 montage (azimuthal
equidistant projection, as in MNE topographic plots). Output: results/0_design/fig1_design.*
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

import kasina_common as K

OUT = K.outdir("0_design")
MONTAGE = ["Fp1", "Fz", "Pz", "PO7", "PO8", "O1", "O2", "Oz"]
POSTERIOR = ["O1", "Oz", "O2", "PO7", "PO8"]


def bar(ax, x0, w, y, h, color, hatch=None, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=color, ec=K.INK,
                                lw=0.6, alpha=alpha, hatch=hatch))


def panel_session(ax):
    blocks = [("Check-in", 2, "#d9d8d4"), ("Rest\n(EC or EO)", 5, "#bdbcb7"), ("Rest\n(EO or EC)", 5, "#bdbcb7"),
              ("Body scan", 5, K.COLOR["bodyscan"]), ("Fire kasina rounds\n(until ~5 min of nimitta)", 12, None),
              ("Spoken report\nand drawing", 6, "#d9d8d4")]
    lights = ["", "on", "on", "dimmed", "off (candle only)", ""]
    x = 0.0
    for (name, dur, col), light in zip(blocks, lights):
        if col is None:   # kasina: alternate gaze (blue) and nimitta (orange) segments
            seq = [(1.6, K.COLOR["candle"]), (2.4, K.COLOR["nimitta"]), (0.6, "#e6e5e1")] * 2 + [(1.6, K.COLOR["candle"]), (2.0, K.COLOR["nimitta"])]
            xx = x
            for w, c in seq:
                bar(ax, xx, w * dur / sum(s[0] for s in seq), 0.55, 0.5, c)
                xx += w * dur / sum(s[0] for s in seq)
        else:
            bar(ax, x, dur, 0.55, 0.5, col)
        ax.text(x + dur / 2, 0.42, name, ha="center", va="top", fontsize=K.fs(6))
        if light:
            ax.text(x + dur / 2, 1.18, light, ha="center", va="bottom", fontsize=K.fs(5.6), color=K.INK2)
        x += dur
    ax.text(-0.3, 1.18, "Room lights:", ha="right", va="bottom", fontsize=K.fs(5.6), color=K.INK2)
    # sleepiness ratings
    for xk in [2, 7, 12, 17, 29]:
        ax.add_patch(Polygon([[xk - 0.35, 1.12], [xk + 0.35, 1.12], [xk, 1.05]], closed=True, fc=K.INK, ec="none"))
    ax.add_patch(Polygon([[31.35, 1.34], [32.05, 1.34], [31.7, 1.27]], closed=True, fc=K.INK, ec="none"))
    ax.text(32.3, 1.18, "KSS rating", ha="left", va="bottom", fontsize=K.fs(5.6), color=K.INK)
    ax.annotate("", xy=(35, 0.05), xytext=(0, 0.05), arrowprops=dict(arrowstyle="->", lw=0.7, color=K.INK2))
    ax.text(35, -0.02, "about 60 min", ha="right", va="top", fontsize=K.fs(5.6), color=K.INK2)
    ax.set(xlim=(-0.5, 35.5), ylim=(-0.35, 1.5))
    ax.axis("off")
    ax.set_title("Recording session (order of the two rest blocks counterbalanced)", pad=2, x=0.025)


def panel_round(ax):
    gaze, nim, rate = 90, 146, 30
    bar(ax, 0, gaze, 0.6, 0.45, K.COLOR["candle"])
    bar(ax, gaze, nim, 0.6, 0.45, K.COLOR["nimitta"])
    bar(ax, gaze + nim, rate, 0.6, 0.45, "#d9d8d4")
    ax.text(gaze / 2, 1.12, "Candle gaze\neyes open, 90 s", ha="center", va="bottom", fontsize=K.fs(6))
    ax.text(gaze + nim / 2, 1.12, "Nimitta\neyes closed until it fades\n(median 146 s)", ha="center", va="bottom",
            fontsize=K.fs(6))
    ax.text(gaze + nim + rate / 2, 1.12, "Ratings\n1–10", ha="center", va="bottom", fontsize=K.fs(6))
    for xv, lab in [(gaze, "bell; eye closure\nlogged"), (gaze + nim, "fade reported\naloud, logged")]:
        ax.plot([xv, xv], [0.5, 1.1], color=K.INK, lw=0.8)
        ax.text(xv, 0.44, lab, ha="center", va="top", fontsize=K.fs(5.4), color=K.INK2)
    # analysed windows
    for x0, x1, y, lab in [(3, gaze, 0.0, "gaze segment"), (gaze + 3, gaze + nim - 2, 0.0, "nimitta segment")]:
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="|-|", lw=0.7, color=K.INK,
                                                                    mutation_scale=2.5))
        ax.text((x0 + x1) / 2, y - 0.06, lab, ha="center", va="top", fontsize=K.fs(5.6))
    ax.text(gaze + nim + rate + 4, 0.82, "× 1–7\nrounds", ha="left", va="center", fontsize=K.fs(6))
    ax.set(xlim=(-5, gaze + nim + rate + 30), ylim=(-0.45, 2.0))
    ax.axis("off")
    ax.set_title("One fire kasina round", pad=2, x=0.05)


def panel_montage(ax):
    mont = mne.channels.make_standard_montage("standard_1020")
    pos = mont.get_positions()["ch_pos"]
    xy = {}
    for ch in MONTAGE + ["Cz", "T7", "T8", "Fpz", "Oz"]:
        x, y, z = pos[ch]
        r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        theta = np.arccos(z / r)              # angle from vertex
        phi = np.arctan2(y, x)
        xy[ch] = (theta / (np.pi / 2) * np.cos(phi), theta / (np.pi / 2) * np.sin(phi))
    rad = np.hypot(*xy["T7"]) * 1.0
    head = Circle((0, 0), rad, fc="white", ec=K.INK, lw=0.9)
    ax.add_patch(head)
    ax.add_patch(Polygon([[-0.09 * rad, rad * 0.995], [0, rad * 1.12], [0.09 * rad, rad * 0.995]], closed=False,
                         fill=False, ec=K.INK, lw=0.9))
    for s in (-1, 1):
        ax.add_patch(FancyBboxPatch((s * rad - 0.035 * rad - (0.05 * rad if s > 0 else 0), -0.16 * rad), 0.085 * rad,
                                    0.32 * rad, boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=K.INK, lw=0.9))
    lab = {"Fp1": (0.0, -0.12, "center", "top"), "Fz": (0.0, -0.11, "center", "top"),
           "Pz": (0.12, 0.0, "left", "center"), "PO7": (-0.10, 0.06, "right", "bottom"),
           "PO8": (0.10, 0.06, "left", "bottom"), "O1": (-0.06, -0.10, "right", "top"),
           "Oz": (0.0, -0.11, "center", "top"), "O2": (0.06, -0.10, "left", "top")}
    for ch in MONTAGE:
        x, y = xy[ch]
        post = ch in POSTERIOR
        ax.add_patch(Circle((x, y), 0.065 * rad, fc=K.COLOR["nimitta"] if post else "white", ec=K.INK, lw=0.7,
                            alpha=0.9 if post else 1.0, zorder=3))
        dx, dy, ha, va = lab[ch]
        ax.text(x + dx * rad, y + dy * rad, ch, ha=ha, va=va, fontsize=K.fs(5.6), zorder=4)
    ax.text(0, -1.38 * rad, "shaded: posterior region\n(O1, Oz, O2, PO7, PO8)\nground on the mastoid",
            ha="center", va="top", fontsize=K.fs(5.6), color=K.INK2)
    ax.set(xlim=(-1.25 * rad, 1.25 * rad), ylim=(-2.0 * rad, 1.25 * rad), aspect="equal")
    ax.axis("off")
    ax.set_title("Electrodes", pad=2, x=0.16)


def main():
    K.setup_style()
    fig = plt.figure(figsize=K.size(K.DOUBLE, 92 * K.MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.9, 1.15], width_ratios=[2.25, 1.0], hspace=0.22, wspace=0.08)
    a = fig.add_subplot(gs[0, :])
    panel_session(a)
    K.panel(a, "A", x=-0.02, y=1.0)
    b = fig.add_subplot(gs[1, 0])
    panel_round(b)
    K.panel(b, "B", x=-0.03, y=1.0)
    c = fig.add_subplot(gs[1, 1])
    panel_montage(c)
    K.panel(c, "C", x=0.0, y=1.0)
    K.save(fig, OUT, "fig1_design")


if __name__ == "__main__":
    main()
