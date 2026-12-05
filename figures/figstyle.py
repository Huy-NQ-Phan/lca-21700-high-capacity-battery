"""Shared figure style: font, sizes, colours and drawing helpers for every figure script.

All sizes and colours come from style.yaml. The rcParams are set once, here, on import; figure scripts never set
fonts or sizes themselves. Geometry helpers work in millimetres at print size.
"""

import re
from pathlib import Path

from matplotlib import rcParams
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
MM = 1 / 25.4                       # inches per millimetre
PT_MM = 25.4 / 72                   # millimetres per point

STYLE = yaml.safe_load(open(HERE / "style.yaml", encoding="utf-8"))
CELLS, STAGES, MATERIALS = STYLE["cells"], STYLE["stages"], STYLE["materials"]
PR = STYLE["print"]
W2, W1 = PR["width_double_mm"], PR["width_single_mm"]
FS_TAG, FS_AXIS, FS_TICK = PR["tag_pt"], PR["axis_label_pt"], PR["tick_label_pt"]
FS_TEXT, FS_GUIDE, FS_KEY = PR["text_pt"], PR["guide_pt"], PR["key_pt"]
GUIDE = PR["guide_color"]
LW, LW_FRAME, MS = PR["line_pt"], PR["frame_pt"], PR["marker_pt"]
DPI = PR["dpi"]
INK = "#000000"
MUTED = "#B0BEC5"                   # context elements (flows, bars) that carry no emphasis
MUTED_TEXT = "#5F6B73"
CO2 = "CO$_2$e"

FONT = PR["font_family"]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": FS_TEXT, "font.weight": "bold",
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.bf": f"{FONT}:bold",
    "mathtext.it": f"{FONT}:italic", "mathtext.sf": FONT, "mathtext.cal": FONT, "mathtext.tt": FONT,
    "mathtext.default": "bf",
    "axes.labelweight": "bold", "axes.labelsize": FS_AXIS, "axes.labelcolor": INK, "axes.labelpad": 3,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": LW_FRAME, "axes.edgecolor": INK, "text.color": INK,
    "xtick.major.width": LW_FRAME, "ytick.major.width": LW_FRAME,
    "xtick.major.size": PR["tick_len_pt"], "ytick.major.size": PR["tick_len_pt"],
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.grid": False, "grid.color": PR["grid_color"], "grid.linewidth": PR["grid_pt"], "grid.linestyle": "-",
    "axes.axisbelow": True, "lines.linewidth": LW, "lines.markersize": MS,
    "legend.fontsize": FS_TEXT, "legend.frameon": False,
    "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
    "svg.hashsalt": "fixed", "path.simplify": True,
})

NO_META = {
    "png": {"Software": None},
    "pdf": {"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None, "Author": None,
            "Title": None},
    "svg": {"Creator": None, "Date": None, "Format": None, "Type": None},
}


def figure_mm(width, height):
    """Figure of the given printed size in millimetres."""
    return plt.figure(figsize=(width * MM, height * MM))


def canvas_mm(fig):
    """One frameless axes over the whole figure whose data units are millimetres (origin lower left)."""
    w, h = fig.get_size_inches() / MM
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    ax.set_autoscale_on(False)
    return ax


def axes_mm(fig, left, bottom, width, height, **kw):
    """Axes placed in millimetres from the lower-left corner of the figure (reproducible layout)."""
    fw, fh = fig.get_size_inches() / MM
    return fig.add_axes([left / fw, bottom / fh, width / fw, height / fh], **kw)


def tag(letter):
    """Panel label in parentheses: "(a)" (user rule 2026-12-03)."""
    return letter if letter.startswith("(") else f"({letter})"


def panel_letter(fig, ax, letter, dx_mm=0.0, dy_mm=1.5):
    """Bold panel letter outside the top-left corner of the axes' outer extent (tick and axis labels included)."""
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fw, fh = fig.get_size_inches() / MM
    return fig.text(bb.x0 + dx_mm / fw, bb.y1 + dy_mm / fh, tag(letter), fontsize=FS_TAG, fontweight="bold",
                    ha="left", va="bottom")


def halo(lw=None):
    """Thin white halo so a line or arrow reads on any background."""
    return [pe.withStroke(linewidth=lw or PR["halo_lw"] + LW, foreground="white")]


def arrow(ax, tail, head, lw=None, color=None, gap_pt=2.0, mutation=8, **kw):
    """Arrow from the true origin `tail` to `head`, stopping a small gap before the target."""
    a = FancyArrowPatch(tail, head, arrowstyle="-|>", lw=lw or PR["arrow_lw"], color=color or PR["arrow_color"],
                        mutation_scale=mutation, shrinkA=0, shrinkB=gap_pt, zorder=6, **kw)
    a.set_path_effects([pe.withStroke(linewidth=PR["halo_lw"] + (lw or PR["arrow_lw"]), foreground="white")])
    a.set_gid("data")
    ax.add_patch(a)
    return a


def guide(ax, x, y, text, **kw):
    """Direct label that names an element (line, band, zone, marker). Near-black or the element's own text color,
    upright, regular weight (user rule 2026-12-03: no light-gray italic text on figures)."""
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    kw.setdefault("color", INK)
    return ax.text(x, y, text, fontsize=FS_GUIDE, fontstyle="normal", fontweight="normal", **kw)


def mix(color, white):
    """Colour mixed with white (white = share of white, 0..1)."""
    import matplotlib.colors as mc
    import numpy as np
    rgb = np.array(mc.to_rgb(color))
    return mc.to_hex(rgb * (1 - white) + white)


def mark_data(*artists):
    """Tag artists as data, so the overlap check tests text against them."""
    for a in artists:
        a.set_gid("data")
    return artists


def save(fig, name):
    """PNG (DPI), PDF and SVG at the printed size, no cropping, no metadata. Returns the three paths."""
    OUT.mkdir(exist_ok=True)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI if ext == "png" else None, metadata=NO_META[ext])
        if ext == "svg":             # neutral element ids (the writer prefixes axis groups with its own name)
            txt = p.read_text(encoding="utf-8")
            p.write_text(re.sub(r'id="matplotlib\.', 'id="', txt), encoding="utf-8")
        paths.append(p)
    return paths


def style_axes(ax, grid_axis="both"):
    """Closed frame (all four spines, same width and color; user rule 2026-12-03), ticks outside on the left and
    bottom only, light grid, bold tick labels."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(rcParams["axes.linewidth"])
        ax.spines[side].set_edgecolor(rcParams["axes.edgecolor"])
    ax.tick_params(top=False, right=False, which="both")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=PR["grid_color"], lw=0.4, alpha=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def row_letters(fig, axes, letters, dy_mm=1.5):
    """Panel letters of one row at a common height, each at the left edge of its panel's outer extent."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [ax.get_tightbbox(r).transformed(inv) for ax in axes]
    fh = fig.get_size_inches()[1] / MM
    top = max(b.y1 for b in boxes) + dy_mm / fh
    return [fig.text(b.x0, top, tag(l), fontsize=FS_TAG, fontweight="bold", ha="left", va="bottom")
            for b, l in zip(boxes, letters)]


def kde(values, grid, bw=None):
    """Gaussian kernel density (Silverman bandwidth), numpy only."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if bw is None:
        bw = 1.06 * v.std(ddof=1) * len(v) ** (-1 / 5)
    z = (np.asarray(grid)[:, None] - v[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(v) * bw * np.sqrt(2 * np.pi))


def raincloud(ax, y, values, color, height=0.38, n_points=250, seed=3, edge=None):
    """Horizontal raincloud at row y (y axis increasing upwards): half-violin above, jittered points below, median tick and 5-95 % bar."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    lo, md, hi = np.percentile(v, [5, 50, 95])
    g = np.linspace(v.min(), v.max(), 300)
    d = kde(v, g)
    d = d / d.max() * height
    poly = ax.fill_between(g, y, y + d, color=color, alpha=0.85, lw=0, zorder=3)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(v), size=min(n_points, len(v)), replace=False)
    pts = ax.scatter(v[pick], y - 0.08 - rng.uniform(0, 0.16, len(pick)), s=1.2, color=color, alpha=0.5, lw=0,
                     zorder=3)
    bar, = ax.plot([lo, hi], [y - 0.02, y - 0.02], color=edge or INK, lw=1.0, zorder=4)
    med, = ax.plot([md, md], [y - 0.1, y + 0.1], color=edge or INK, lw=1.6, zorder=5)
    mark_data(poly, pts, bar, med)
    return lo, md, hi
