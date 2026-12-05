from __future__ import annotations
import io, hashlib
from typing import Any, Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# A fixed style so renders are reproducible across runs/hosts.
STYLE = dict(facecolor="white", edgecolor="none")
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 100, "font.size": 11,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
})


def render(spec_image: Dict[str, Any], seed: int) -> bytes:
    """Render one image exactly as the spec says. Pure function of inputs."""
    kind = spec_image["kind"]
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    if kind == "bar_chart":
        fig = _bar_chart(spec_image, rng)
    elif kind == "count_objects":
        fig = _count_objects(spec_image, rng)
    elif kind == "spatial_grid":
        fig = _spatial_grid(spec_image, rng)
    elif kind == "line_chart":
        fig = _line_chart(spec_image, rng)
    else:
        raise ValueError(f"unknown image kind {kind}")
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return buf.getvalue()


def _category_labels(rng, n: int, pool):
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[i] for i in idx]


def _bar_chart(img: Dict[str, Any], rng):
    cats = img["categories"]
    vals = img["values"]
    fig, ax = plt.subplots(figsize=(img.get("width", 5.2), img.get("height", 3.6)))
    xs = np.arange(len(cats))
    ax.bar(xs, vals, color=img.get("color", "#4878CF"), width=img.get("bar_width", 0.62))
    ax.set_xticks(xs)
    ax.set_xticklabels(cats, rotation=img.get("rotation", 0))
    ax.set_ylabel(img.get("ylabel", "value"))
    ax.set_ylim(0, max(vals) * img.get("ylim_pad", 1.18))
    if img.get("title"):
        ax.set_title(img["title"])
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _line_chart(img: Dict[str, Any], rng):
    xs = np.array(img["x"], dtype=float)
    ys = np.array(img["y"], dtype=float)
    fig, ax = plt.subplots(figsize=(img.get("width", 5.2), img.get("height", 3.6)))
    ax.plot(xs, ys, marker="o", color=img.get("color", "#D65F5F"))
    ax.set_xticks(img.get("xticks", xs))
    ax.set_xticklabels(img.get("xticklabels", [str(v) for v in xs]))
    ax.set_xlabel(img.get("xlabel", ""))
    ax.set_ylabel(img.get("ylabel", "value"))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _count_objects(img: Dict[str, Any], rng):
    from matplotlib.patches import Circle, RegularPolygon, Rectangle
    n_cells = img["grid"]
    colors = img["colors"]          # list of (name, hex) pairs present in scene
    shapes = img["shapes"]          # list of shape names present
    counts = img["counts"]          # dict {(color, shape): count}
    fig, ax = plt.subplots(figsize=(img.get("width", 4.6), img.get("height", 4.6)))
    ax.set_xlim(0, n_cells); ax.set_ylim(0, n_cells)
    ax.set_aspect("equal"); ax.axis("off")
    cells = [(x, y) for x in range(n_cells) for y in range(n_cells)]
    rng.shuffle(cells)
    slot = 0
    shape_fn = {
        "circle": lambda ax, cx, cy, col: ax.add_patch(Circle((cx + .5, cy + .5), .33, color=col)),
        "triangle": lambda ax, cx, cy, col: ax.add_patch(RegularPolygon((cx + .5, cy + .5), 3, radius=.38, color=col, orientation=0)),
        "square": lambda ax, cx, cy, col: ax.add_patch(Rectangle((cx + .18, cy + .18), .64, .64, color=col)),
        "pentagon": lambda ax, cx, cy, col: ax.add_patch(RegularPolygon((cx + .5, cy + .5), 5, radius=.4, color=col)),
    }
    for cname, chex in colors:
        for shape_name in shapes:
            cnt = counts.get(f"{cname}|{shape_name}", 0)
            for _ in range(cnt):
                cx, cy = cells[slot]; slot += 1
                shape_fn[shape_name](ax, cx, cy, chex)
    return fig


def _spatial_grid(img: Dict[str, Any], rng):
    from matplotlib.patches import Circle, Rectangle, RegularPolygon
    n = img["grid"]
    placements = img["placements"]  # list of (row, col, shape, color)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.set_xlim(0, n); ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for e in ax.spines.values():
        e.set_linewidth(1.2)
    for i in range(1, n):
        ax.axhline(i, color="#CCCCCC", lw=.6)
        ax.axvline(i, color="#CCCCCC", lw=.6)
    fn = {
        "circle": lambda ax, cx, cy, col: ax.add_patch(Circle((cx + .5, cy + .5), .34, color=col)),
        "square": lambda ax, cx, cy, col: ax.add_patch(Rectangle((cx + .2, cy + .2), .6, .6, color=col)),
        "triangle": lambda ax, cx, cy, col: ax.add_patch(RegularPolygon((cx + .5, cy + .5), 3, radius=.4, color=col)),
        "diamond": lambda ax, cx, cy, col: ax.add_patch(RegularPolygon((cx + .5, cy + .5), 4, radius=.42, color=col, orientation=np.pi / 4)),
        "pentagon": lambda ax, cx, cy, col: ax.add_patch(RegularPolygon((cx + .5, cy + .5), 5, radius=.4, color=col)),
    }
    for (row, col, shape, colr) in placements:
        fn[shape](ax, col, n - 1 - row, colr)   # row 0 = top visually
    return fig


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
