"""Draws the course figures (sigmoid, forward pass, backward pass, error hill) into docs/course/figures.

The figures use the course's plain-algebra notation. Text is converted to paths, so the SVGs look the same everywhere.
Needs matplotlib and numpy.  Usage, from the project folder:  python docs/course/make_figures.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "svg.fonttype": "path",
                     "svg.hashsalt": "slnn-course", "axes.unicode_minus": True})

INK, MUTED, FAINT, PAPER = "#1B2A41", "#5B6778", "#9AA4B2", "#FFFFFF"
BLUE, ORANGE, TINT, WARM = "#257de0", "#f47230", "#EAF1FB", "#FDEEE6"

sig = lambda z: 1 / (1 + math.exp(-z))


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": None}, facecolor=PAPER)
    plt.close(fig)


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.grid(True, color="#E6E9EE", linewidth=0.8); ax.set_axisbelow(True)


# ------------------------------------------------------------------ the sigmoid curve

def sigmoid_curve():
    fig, ax = plt.subplots(figsize=(8.0, 4.3), dpi=100)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.14)
    z = np.linspace(-7, 7, 400)
    ax.plot(z, 1 / (1 + np.exp(-z)), color=BLUE, linewidth=2.2, zorder=3)
    for y, text in ((1, "never quite reaches 1"), (0, "never quite reaches 0")):
        ax.axhline(y, color=MUTED, linewidth=0.9, linestyle=(0, (5, 4)), zorder=2)
        ax.text(-6.8 if y == 1 else 6.8, y + (-0.045 if y == 1 else 0.045), text, fontsize=11.5, color=MUTED,
                ha="left" if y == 1 else "right", va="top" if y == 1 else "bottom")
    points = [(0.0, "sigmoid(0) = 0.5", (-118, 22)),
              (0.3775, r"$h_1$: sigmoid(0.3775) = 0.5933", (-208, 46)),
              (1.1059, r"$o_1$: sigmoid(1.1059) = 0.7514", (26, -40))]
    for zz, text, off in points:
        yy = sig(zz)
        ax.plot([zz], [yy], marker="o", markersize=7, color=INK, markeredgecolor=PAPER, markeredgewidth=1.6, zorder=4)
        ax.annotate(text, (zz, yy), xytext=off, textcoords="offset points", fontsize=12, color=INK,
                    arrowprops=dict(arrowstyle="-", color=FAINT, linewidth=0.8, shrinkA=2, shrinkB=5))
    ax.set_xlim(-7, 7); ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel(r"$z$  (the neuron's total input)", fontsize=13, color=INK)
    ax.set_ylabel(r"sigmoid($z$)  (the neuron's output)", fontsize=13, color=INK)
    style_axes(ax)
    save(fig, "sigmoid.svg")


# ------------------------------------------------------------------ network drawings

X, Y, R = [0.0, 4.6, 9.2], [3.0, 0.4], 0.46
NAMES = [["x_1", "x_2"], ["h_1", "h_2"], ["o_1", "o_2"]]
WEIGHTS = {(0, 0, 0): ("w_1", "0.15"), (0, 1, 0): ("w_2", "0.20"), (0, 0, 1): ("w_3", "0.25"),
           (0, 1, 1): ("w_4", "0.30"), (1, 0, 0): ("w_5", "0.40"), (1, 1, 0): ("w_6", "0.45"),
           (1, 0, 1): ("w_7", "0.50"), (1, 1, 1): ("w_8", "0.55")}
HALO = dict(boxstyle="round,pad=0.18,rounding_size=0.12", facecolor=PAPER, edgecolor="none")


def network_canvas():
    fig = plt.figure(figsize=(9.6, 5.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-2.4, 11.6); ax.set_ylim(-2.3, 4.99); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def arrow(ax, p, q, color=INK, lw=1.1, ls="-", z=2, shrink=True):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=5,head_width=2.6", mutation_scale=1,
                                 shrinkA=R * 72 * 0.62 if shrink else 0, shrinkB=R * 72 * 0.66, color=color,
                                 linewidth=lw, linestyle=ls, zorder=z))


def nodes(ax, fills):
    for c in range(3):
        for r in range(2):
            ax.add_patch(Circle((X[c], Y[r]), R, facecolor=fills[c], edgecolor=INK, linewidth=1.5, zorder=3))
            ax.text(X[c], Y[r] - 0.02, rf"${NAMES[c][r]}$", fontsize=18, color=INK, ha="center", va="center",
                    zorder=4)


def value_tag(ax, x, y, lines, color=INK, size=11.5):
    ax.text(x, y, "\n".join(lines), fontsize=size, color=color, ha="center", va="top", linespacing=1.35,
            zorder=5, bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.15", facecolor=PAPER, edgecolor=FAINT,
                                linewidth=0.7))


def forward_pass():
    fig, ax = network_canvas()
    for (layer, i, j), (wn, val) in WEIGHTS.items():
        p, q = (X[layer], Y[i]), (X[layer + 1], Y[j])
        arrow(ax, p, q)
        t = 0.30 if layer == 0 else 0.70
        ax.text(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, val, fontsize=12, color=MUTED,
                ha="center", va="center", bbox=HALO, zorder=4)
    nodes(ax, [TINT, PAPER, TINT])
    for r, v in enumerate(["0.05", "0.10"]):
        ax.text(X[0], Y[r] - R - 0.12, v, fontsize=13, color=INK, ha="center", va="top", weight="bold")
    tags = {(1, 0): ["total 0.3775", "output 0.5933"], (1, 1): ["total 0.3925", "output 0.5969"],
            (2, 0): ["total 1.1059", "output 0.7514"], (2, 1): ["total 1.2249", "output 0.7729"]}
    for (c, r), lines in tags.items():
        value_tag(ax, X[c], Y[r] - R - 0.12, lines)
    ax.text(X[1], 4.55, r"add up, then sigmoid  (bias $b_1$ = 0.35)", fontsize=12.5, color=MUTED, ha="center",
            style="italic")
    ax.text(X[2], 4.55, r"add up, then sigmoid  (bias $b_2$ = 0.60)", fontsize=12.5, color=MUTED, ha="center",
            style="italic")
    ax.text(X[0], 4.55, "inputs", fontsize=12.5, color=MUTED, ha="center", style="italic")
    ax.add_patch(FancyArrowPatch((-1.6, -2.0), (10.8, -2.0), arrowstyle="-|>,head_length=7,head_width=3.5",
                                 mutation_scale=1, color=BLUE, linewidth=1.6))
    ax.text(4.6, -1.82, "values flow forwards", fontsize=12.5, color=BLUE, ha="center", va="bottom")
    save(fig, "forward-pass.svg")


def backward_pass():
    fig, ax = network_canvas()
    for (layer, i, j), (wn, val) in WEIGHTS.items():
        p, q = (X[layer], Y[i]), (X[layer + 1], Y[j])
        ax.add_line(Line2D([p[0], q[0]], [p[1], q[1]], color=FAINT, linewidth=1.0, zorder=1))
    # blame travels backwards along the hidden -> output weights
    for i in range(2):
        for j in range(2):
            arrow(ax, (X[2], Y[j]), (X[1], Y[i]), color=ORANGE, lw=1.5, z=2)
    nodes(ax, [PAPER, WARM, WARM])
    for r, (t, o) in enumerate([("0.01", "0.7514"), ("0.99", "0.7729")]):
        ax.text(X[2] + R + 0.25, Y[r] + 0.32, rf"target $t_{r + 1}$ = {t}", fontsize=12, color=MUTED, va="bottom")
    tags = {(2, 0): [r"blame 0.1385", "(too high)"], (2, 1): [r"blame $-$0.0381", "(too low)"],
            (1, 0): ["blame 0.00877"], (1, 1): ["blame 0.00995"]}
    for (c, r), lines in tags.items():
        value_tag(ax, X[c], Y[r] - R - 0.12, lines, color=INK)
    ax.text(X[2], 4.55, "compare with the targets", fontsize=12.5, color=MUTED, ha="center", style="italic")
    ax.text(X[1], 4.55, "share the blame backwards", fontsize=12.5, color=MUTED, ha="center", style="italic")
    ax.text(X[0], 4.55, "inputs are not blamed", fontsize=12.5, color=MUTED, ha="center", style="italic")
    ax.add_patch(FancyArrowPatch((10.8, -2.0), (-1.6, -2.0), arrowstyle="-|>,head_length=7,head_width=3.5",
                                 mutation_scale=1, color=ORANGE, linewidth=1.6))
    ax.text(4.6, -1.82, "blame flows backwards", fontsize=12.5, color=ORANGE, ha="center", va="bottom")
    save(fig, "backward-pass.svg")


# ------------------------------------------------------------------ the error "hill" for one weight

def error_hill():
    h1, h2 = sig(0.3775), sig(0.3925)
    e2 = 0.5 * (0.99 - sig(0.50 * h1 + 0.55 * h2 + 0.60)) ** 2
    E = lambda w5: 0.5 * (0.01 - sig(w5 * h1 + 0.45 * h2 + 0.60)) ** 2 + e2
    slope = (sig(0.4 * h1 + 0.45 * h2 + 0.6) - 0.01) * sig(1.1059059671) * (1 - sig(1.1059059671)) * h1

    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=100)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.14)
    w = np.linspace(-6.5, 2.5, 400)
    ax.plot(w, [E(v) for v in w], color=INK, linewidth=2.0, zorder=3)
    w0 = 0.40
    tw = np.array([w0 - 1.6, w0 + 1.6])
    ax.plot(tw, E(w0) + slope * (tw - w0), color=BLUE, linewidth=1.4, linestyle=(0, (5, 3)), zorder=3)
    ax.plot([w0], [E(w0)], marker="o", markersize=8, color=BLUE, markeredgecolor=PAPER, markeredgewidth=1.8, zorder=5)
    ax.annotate(f"start: $w_5$ = 0.40, error = {E(w0):.4f}\nslope here = {slope:.4f}", (w0, E(w0)),
                xytext=(-262, 34), textcoords="offset points", fontsize=12, color=INK,
                arrowprops=dict(arrowstyle="-", color=FAINT, linewidth=0.8, shrinkA=2, shrinkB=6))
    for rate, color, off in ((0.5, ORANGE, (-30, -64)), (40.5, ORANGE, (-150, 30))):
        w1 = w0 - rate * slope
        ax.plot([w1], [E(w1)], marker="o", markersize=7, color=color, markeredgecolor=PAPER, markeredgewidth=1.6,
                zorder=5)
        ax.annotate(f"rate {rate}: new $w_5$ = {w1:.4f}\nerror = {E(w1):.4f}".replace("-", "\u2212"),
                    (w1, E(w1)), xytext=off,
                    textcoords="offset points", fontsize=12, color=INK,
                    arrowprops=dict(arrowstyle="-", color=FAINT, linewidth=0.8, shrinkA=2, shrinkB=6))
    ax.set_xlim(-6.5, 2.5); ax.set_ylim(0, 0.42)
    ax.set_xlabel(r"value of weight $w_5$  (all other weights kept at their starting values)", fontsize=12.5,
                  color=INK)
    ax.set_ylabel(r"total error $E$", fontsize=13, color=INK)
    style_axes(ax)
    save(fig, "error-hill.svg")
    return slope


# ------------------------------------------------------------------ cover art (light lines for the dark cover)

def cover_art():
    navy, line, soft = "#14213A", "#9DB0C9", "#B9C6D8"
    fig = plt.figure(figsize=(7.2, 3.5), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.5, 4.7); ax.set_ylim(-0.75, 1.95); ax.set_aspect("equal"); ax.axis("off")
    xs = np.linspace(-1.5, 4.7, 400)
    curve = -0.5 + 2.15 / (1 + np.exp(-(xs - 1.6) * 2.1))
    ax.plot(xs, curve, color=BLUE, lw=9, alpha=0.07, solid_capstyle="round", zorder=0)
    ax.plot(xs, curve, color=BLUE, lw=1.8, alpha=0.45, zorder=0)
    pos = {"x1": (0, 1.2), "x2": (0, 0), "h1": (1.6, 1.2), "h2": (1.6, 0), "o1": (3.2, 1.2), "o2": (3.2, 0)}
    weights = [("x1", "h1", "0.15"), ("x2", "h1", "0.20"), ("x1", "h2", "0.25"), ("x2", "h2", "0.30"),
               ("h1", "o1", "0.40"), ("h2", "o1", "0.45"), ("h1", "o2", "0.50"), ("h2", "o2", "0.55")]
    for a, b, w in weights:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0, x1], [y0, y1], color=line, lw=1.3, alpha=0.7, zorder=1)
        t = 0.3 if y0 == y1 else 0.27
        ax.text(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, w, fontsize=9.5, color="#8EA2BD", ha="center", va="center",
                zorder=2, bbox=dict(boxstyle="round,pad=0.18", fc=navy, ec="none"))
    styles = {"x": ("#1E2F4D", "#C9D4E3"), "h": (BLUE, "#9CC5F5"), "o": (ORANGE, "#F9B38E")}
    for name, (x, y) in pos.items():
        face, edge = styles[name[0]]
        ax.add_patch(Circle((x, y), 0.3, fc=face, ec=edge, lw=1.8, zorder=3))
        ax.text(x, y - 0.01, f"${name[0]}_{name[1]}$", fontsize=18, color="white", ha="center", va="center", zorder=4)
    for (x, y), value in (((0, 1.2), "0.05"), ((0, 0), "0.10")):
        ax.add_patch(FancyArrowPatch((x - 0.78, y), (x - 0.33, y), arrowstyle="-|>", mutation_scale=10, color=soft, lw=1.1))
        ax.text(x - 0.84, y, value, fontsize=12, color=soft, ha="right", va="center")
    for (x, y), value in (((3.2, 1.2), "0.01"), ((3.2, 0), "0.99")):
        ax.add_patch(FancyArrowPatch((x + 0.33, y), (x + 0.78, y), arrowstyle="-|>", mutation_scale=10, color=soft, lw=1.1))
        ax.text(x + 0.84, y, value, fontsize=12, color=soft, ha="left", va="center")
    ax.text(-1.06, 1.62, "inputs", fontsize=10.5, color="#8EA2BD", ha="center", style="italic")
    ax.text(4.26, -0.45, "targets", fontsize=10.5, color="#8EA2BD", ha="center", style="italic")
    fig.savefig(OUT / "cover-art.svg", metadata={"Date": None, "Creator": None}, transparent=True)
    plt.close(fig)


sigmoid_curve()
forward_pass()
backward_pass()
error_hill()
cover_art()
print("written:", sorted(p.name for p in OUT.glob("*.svg")))
