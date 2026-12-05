"""Layout check run on every figure: text overlaps at final size (reported as warnings, font-dependent).

Text overlap: every visible text is tested against every other text (bounding boxes) and against the pixels of the
artists tagged as data (gid "data": flows, nodes, bars, lines, arrows), rendered alone at print size. A text that
leaves the figure is also reported. Neighbouring tick labels of one axis must be at least 0.8 mm apart side by side (0.4 mm stacked). No text below 7 pt;
no figure larger than 183 x 200 mm (the SI page). No light-gray text: gray text no lighter than the
axis labels, colored text at least 3:1 on white.
"""

import re
import struct
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.spines import Spine
from matplotlib.text import Text



def _texts(fig):
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if any(not a.get_visible() for a in _parents(t)):
            continue
        out.append(t)
    return out


def _parents(artist):
    a = artist.axes
    return [a] if a is not None else []


def _lum(rgb):
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def text_colors(texts, min_contrast=3.0):
    """No light-gray text (user rule 2026-12-03). A gray text (saturation < 0.25) must be no lighter than the axis
    labels; a colored text needs at least 3:1 contrast on white. White text is allowed (it sits on colored fills)."""
    import colorsys
    from matplotlib import rcParams
    from matplotlib.colors import to_rgb
    l_axis = colorsys.rgb_to_hls(*to_rgb(rcParams["axes.labelcolor"]))[1]
    out = []
    for t in texts:
        rgb = to_rgb(t.get_color())
        if min(rgb) > 0.95:
            continue
        _, l, sat = colorsys.rgb_to_hls(*rgb)
        contrast = 1.05 / (_lum(rgb) + 0.05)
        if sat < 0.25 and l > l_axis + 0.02:
            out.append(f"gray text lighter than the axis labels ({t.get_color()}): {t.get_text()!r}")
        elif contrast < min_contrast:
            out.append(f"text contrast {contrast:.1f}:1 < {min_contrast}:1 ({t.get_color()}): {t.get_text()!r}")
    return out


def _axis_texts(fig):
    """Tick labels, axis labels, offset texts and titles: the texts that belong outside the frame."""
    out = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            out.add(id(axis.label)); out.add(id(axis.get_offset_text()))
            for t in axis.get_ticklabels(which="both"):
                out.add(id(t))
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                out.add(id(tk.label1)); out.add(id(tk.label2))
        for t in (ax.title, ax._left_title, ax._right_title):
            out.add(id(t))
        for child in ax.get_children():               # secondary axes
            if type(child).__name__ == "SecondaryAxis":
                out |= _axis_texts_of(child)
    return out


def _axis_texts_of(ax):
    out = set()
    for axis in (ax.xaxis, ax.yaxis):
        out.add(id(axis.label)); out.add(id(axis.get_offset_text()))
        for tk in axis.get_major_ticks() + axis.get_minor_ticks():
            out.add(id(tk.label1)); out.add(id(tk.label2))
    return out


PANEL_TAG = re.compile(r"^\(\w{1,2}\)$")


def texts_inside(fig, texts, boxes, r, tol_px=1.0):
    """Every legend and annotation sits inside a plot frame (user 2026-12-03). Exempt: tick labels, axis labels,
    panel labels "(a)", and texts on schematic canvases (axes with the axis switched off: Fig. 1, Fig. 2 Sankey)."""
    skip = _axis_texts(fig)
    data_ax = [ax.get_window_extent(r) for ax in fig.axes if ax.axison and type(ax).__name__ != "SecondaryAxis"]
    canvas = [ax.get_window_extent(r) for ax in fig.axes if not ax.axison]
    def within(b, c):
        return b.x0 >= c.x0 - tol_px and b.x1 <= c.x1 + tol_px and b.y0 >= c.y0 - tol_px and b.y1 <= c.y1 + tol_px
    out = []
    for t, b in zip(texts, boxes):
        if id(t) in skip or t.get_gid() == "ticklabel" or PANEL_TAG.match(t.get_text().strip()):
            continue
        if any(within(b, c) for c in data_ax):
            continue
        if any(within(b, c) for c in canvas) and not any(b.overlaps(c) for c in data_ax):
            continue
        out.append(f"outside the plot frame: {t.get_text()!r}")
    return out


def text_overlaps(fig, dpi=300, tol_px=0.5, margin_mm=1.0, tick_gap_mm=0.8, tick_gap_y_mm=0.4, min_pt=7.0, max_h_mm=200.0, frame=True, inside=True):
    """List of overlap findings (empty = pass). Texts must stay `margin_mm` inside the figure edge."""
    fig.set_dpi(dpi)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = _texts(fig)
    boxes = [t.get_window_extent(r) for t in texts]
    W, H = fig.canvas.get_width_height()
    issues = []

    issues += text_colors(texts)
    for ax in fig.axes:                                # closed frames on every plot axes (user rule 2026-12-03)
        if ax.axison and type(ax).__name__ != "SecondaryAxis":
            open_sides = [k for k in ("top", "right", "left", "bottom") if not ax.spines[k].get_visible()]
            if open_sides:
                issues.append(f"axes with an open frame ({', '.join(open_sides)}): {ax.get_xlabel() or ax.get_ylabel()!r}")
    if inside:                                         # legends and annotations inside the frame (user 2026-12-03)
        issues += texts_inside(fig, texts, boxes, r)
    for t in texts:                                   # printed size: nothing below 7 pt
        if t.get_fontsize() < min_pt - 1e-6:
            issues.append(f"font {t.get_fontsize():.1f} pt < {min_pt} pt: {t.get_text()!r}")
    W_mm, H_mm = (v * 25.4 for v in fig.get_size_inches())
    if W_mm > 183.0 + 1e-6 or H_mm > max_h_mm + 1e-6:
        issues.append(f"figure {W_mm:.0f} x {H_mm:.0f} mm exceeds the page (183 x {max_h_mm:.0f} mm)")
    m = margin_mm * dpi / 25.4
    for t, b in zip(texts, boxes):
        if b.x0 < m or b.y0 < m or b.x1 > W - m or b.y1 > H - m:
            issues.append(f"closer than {margin_mm} mm to the figure edge: {t.get_text()!r}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = boxes[i], boxes[j]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > tol_px and oy > tol_px:
                issues.append(f"text/text: {texts[i].get_text()!r} x {texts[j].get_text()!r}")

    # tick labels of one axis must keep a clear gap from their neighbours
    for ax in fig.axes:
        for axis, horiz in ((ax.xaxis, True), (ax.yaxis, False)):
            labs = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text().strip()]
            bb = \
                sorted(((t.get_window_extent(r), t.get_text()) for t in labs),
                       key=lambda e: e[0].x0 if horiz else e[0].y0)
            for (a, ta), (b, tb) in zip(bb, bb[1:]):
                d = (b.x0 - a.x1) if horiz else (b.y0 - a.y1)
                lim = tick_gap_mm if horiz else tick_gap_y_mm
                if d < lim * dpi / 25.4:
                    issues.append(f"tick labels closer than {lim} mm: {ta!r} x {tb!r} ({d * 25.4 / dpi:.2f} mm)")

    # data layer alone
    saved = []
    for a in fig.findobj():
        if a is fig or isinstance(a, Axes):
            continue
        saved.append((a, a.get_visible()))
        if a.get_gid() != "data" and not (isinstance(a, Spine) and frame):   # frames count as data (closed axes)
            a.set_visible(False)
    fig.patch.set_visible(False)
    for ax in fig.axes:
        ax.patch.set_visible(False)
    fig.canvas.draw()
    alpha = np.asarray(fig.canvas.buffer_rgba())[..., 3] > 8
    for a, v in saved:
        a.set_visible(v)
    fig.patch.set_visible(True)
    for ax in fig.axes:
        ax.patch.set_visible(ax.axison)
    fig.canvas.draw()

    for t, b in zip(texts, boxes):
        if t.get_gid() == "on_fill":                  # label printed on its own bar/segment (contrast checked)
            continue
        x0, x1 = int(np.floor(b.x0 + 1)), int(np.ceil(b.x1 - 1))
        y0, y1 = int(np.floor(H - b.y1 + 1)), int(np.ceil(H - b.y0 - 1))
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W), min(y1, H)
        if x1 > x0 and y1 > y0 and alpha[y0:y1, x0:x1].any():
            issues.append(f"text/data: {t.get_text()!r} ({int(alpha[y0:y1, x0:x1].sum())} px at {x0 * 25.4 / dpi:.0f},{(H - y1) * 25.4 / dpi:.0f} mm)")
    return issues


def _png_chunks(p):
    data = Path(p).read_bytes()[8:]
    i, out = 0, []
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        out.append((data[i + 4:i + 8].decode("latin-1"), data[i + 8:i + 8 + n]))
        i += 12 + n
    return out



def run(fig, paths):
    """Layout check only (text overlaps, text near the figure edge). The result depends on the fonts installed on
    the machine, so flags are reported as warnings and never stop the run."""
    ov = text_overlaps(fig)
    names = ", ".join(Path(p).name for p in paths)
    if ov:
        return f"layout warnings (font-dependent): {'; '.join(ov)} ({names})"
    return f"layout ok ({names})"
