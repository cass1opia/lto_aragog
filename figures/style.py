from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.transforms import Bbox

OUT = Path(__file__).resolve().parent / "out"
TEXTWIDTH = 15 / 2.54

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.labelcolor": "#111111",
    "xtick.color": "#333333", "ytick.color": "#333333", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#EBEBEB", "grid.linewidth": 0.4,
    "lines.linewidth": 1.0, "lines.markersize": 4, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

INK, INK_1, INK_2, INK_3, FILL = "#111111", "#2B2B2B", "#52514e", "#8a8984", "#D9D8D3"
VARIANTS = ["V1", "V3", "V9", "V11"]
VARIANT_C = {"V1": "#93b5dc", "V3": "#2f9a8a", "V9": "#6a5acd", "V11": "#1b2a4a"}
SLOTH_ALPHA = 0.55
ARAGOG_LS, SLOTH_LS = "-", (0, (4, 2))
TIME_TICKS = (0.001, 0.01, 0.1, 1, 10, 60, 600)
TIME_LIM_CDF = (0.003, 600)
TIME_LIM_SEEDS = (0.0002, 1000)
PLOT_LEFT_CM, PLOT_RIGHT_CM = 1.9, 14.6
LABEL_GAP_PT, LETTER_GAP_PT = 13, 14


def figsize(width=1.0, aspect=0.45):
    return TEXTWIDTH * width, TEXTWIDTH * width * aspect


def panel_label(ax, text):
    ax._panel_letter = text


def _fix_margins(fig):
    if getattr(fig, "_fixed_margins", False):
        w = fig.get_figwidth() * 2.54
        fig.subplots_adjust(left=PLOT_LEFT_CM / w, right=PLOT_RIGHT_CM / w)


def tight(fig, margins=True, **kw):
    fig._tight_kw = kw
    fig._fixed_margins = margins
    fig.tight_layout(**kw)
    _fix_margins(fig)


def _bottom_labels(fig):
    """Axis labels on one baseline per row, panel letters centred below them."""
    lettered = [a for a in fig.axes if getattr(a, "_panel_letter", None)]
    if not lettered:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    rows = {}
    for a in lettered:
        rows.setdefault(round(a.get_position().y0, 3), []).append(a)
    for group in rows.values():
        def ticks_bottom(a):
            ys = [t.get_window_extent(r).y0 for t in a.get_xticklabels() if t.get_visible() and t.get_text()]
            return min(ys, default=a.get_window_extent(r).y0)
        base = min(ticks_bottom(a) for a in group) - LABEL_GAP_PT * pt
        for a in group:
            if a.get_xlabel():
                y0 = a.get_window_extent(r).y0
                a.annotate(a.get_xlabel(), xy=(0.5, 0), xycoords="axes fraction", xytext=(0, (base - y0) / pt),
                           textcoords="offset points", ha="center", va="baseline",
                           fontsize=mpl.rcParams["axes.labelsize"], color=INK)
                a.set_xlabel("")
        fig.canvas.draw()
        lowest = min(a.get_tightbbox(r).y0 for a in group)
        for a in group:
            y0 = a.get_window_extent(r).y0
            a.annotate(a._panel_letter, xy=(0.5, 0), xycoords="axes fraction",
                       xytext=(0, (lowest - y0) / pt - LETTER_GAP_PT), textcoords="offset points",
                       ha="center", va="baseline", fontsize=9, color=INK)
    if hasattr(fig, "_tight_kw"):
        fig.tight_layout(**fig._tight_kw)
        _fix_margins(fig)


def save(fig, name, full_width=True):
    """full_width: the PDF is exactly as wide as the text, so all plot areas line up."""
    OUT.mkdir(exist_ok=True)
    _bottom_labels(fig)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    pad = mpl.rcParams["savefig.pad_inches"]
    pdf = OUT / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches=Bbox([[0, tb.y0 - pad], [fig.get_figwidth(), tb.y1 + pad]]) if full_width else "tight")
    plt.close(fig)
    print(pdf)


def secs(v, _p=None):
    if v < 0.0095:
        return f"{v * 1000:.0f} ms" if v * 1000 >= 1 else f"{v * 1000:.1f} ms"
    if v < 1:
        return f"{v * 1000:.0f} ms"
    if v < 60:
        return f"{v:.0f} s"
    return f"{v / 60:.0f} min"


def log_seconds(ax, axis="x", ticks=TIME_TICKS, lim=None):
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}ticks")(list(ticks))
    a = getattr(ax, f"{axis}axis")
    a.set_major_formatter(FuncFormatter(secs))
    a.set_minor_formatter(NullFormatter())
    if lim:
        getattr(ax, f"set_{axis}lim")(*lim)


def log_x(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def pow10_axis(axis):
    def fmt(v, _p=None):
        if v <= 0:
            return ""
        e = int(round(np.log10(v)))
        return f"{v:,.0f}" if e <= 3 else rf"$10^{{{e}}}$"
    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_formatter(NullFormatter())


def weighted_quantile(v, w, q):
    order = np.argsort(v)
    v, w = v[order], w[order]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(q * w.sum(), c, v)


def kernel(x, v, grid, q, bw, min_n=30):
    """Gaussian kernel over log10(x): weighted q-quantile of v near each grid point, NaN below min_n pairs."""
    lx = np.log10(np.asarray(x, dtype=float))
    v = np.asarray(v, dtype=float)
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(np.log10(grid)):
        w = np.exp(-0.5 * ((lx - g) / bw) ** 2)
        if w.sum() < min_n or w.sum() ** 2 / (w ** 2).sum() < min_n:
            continue
        out[i] = weighted_quantile(v, w, q)
    return out


def variant_legend(fig, extra=()):
    handles = [Line2D([], [], color=VARIANT_C[v], lw=1.8) for v in VARIANTS] + [h for h, _ in extra]
    labels = [f"$V_{{{v[1:]}}}$" for v in VARIANTS] + [label for _, label in extra]
    return fig.legend(handles, labels, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.07),
                      handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=3.2 if extra else None)


def method_handles():
    aragog = tuple(Line2D([], [], color=VARIANT_C[v], lw=1.6) for v in VARIANTS)
    sloth = tuple(Line2D([], [], color=VARIANT_C[v], lw=1.4, ls=SLOTH_LS, alpha=SLOTH_ALPHA) for v in VARIANTS)
    return [(aragog, "Aragog"), (sloth, "Sloth")]
