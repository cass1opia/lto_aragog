"""Builds every figure of the thesis from results/ into figures/out/.

    uv run python figures/make_figures.py
"""

import math

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter

import data
import style as st
from data import ARAGOG_OF, CORPORA, SLOTH_OF, TIMEOUT_S as T, load, load_wide, wide
from style import VARIANT_C, VARIANTS

TIMEOUT_C, OOM_C = "#B5B4AE", "#E4E3DE"
K_FMT = FuncFormatter(lambda v, _p: f"{v / 1e6:.0f}M" if v >= 1e6 else f"{v / 1000:.0f}k" if v >= 1000 else f"{v:.0f}")


def search_space(n_max=36):
    def counts(n):
        free = sum(math.factorial(k) * math.comb(n, k) ** 2 for k in range(n + 1))
        contiguous = 1 + sum(math.factorial(k) * (n - k + 1) ** 2 for k in range(1, n + 1))
        both = 1 + sum((n - k + 1) ** 2 for k in range(1, n + 1))
        return free, contiguous, math.comb(2 * n, n), both

    series = [("No constraint", st.INK_1, "-"), ("Contiguous", st.INK_3, (0, (4, 2))),
              ("Ordered", st.INK_2, (0, (1.2, 1.6))), ("Ord., Cont.", st.INK_1, (0, (5, 1.5, 1.2, 1.5)))]
    xs = np.arange(1, n_max + 1)
    cols = list(zip(*(counts(int(n)) for n in xs)))
    fig, ax = st.plt.subplots(figsize=st.figsize(0.8, 0.55))
    for values, (label, color, ls) in zip(cols, series):
        y = np.array([float(v) for v in values])
        ax.plot(xs, y, color=color, ls=ls, lw=1.2)
        ax.annotate(label, xy=(xs[-1], y[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=8, color=st.INK, annotation_clip=False)
    ax.set_yscale("log")
    ax.set_xlim(1, n_max)
    ax.set_ylim(1, float(cols[0][-1]) * 20)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35])
    ax.set_yticks([10.0 ** e for e in range(0, 49, 8)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: rf"$10^{{{int(round(np.log10(v)))}}}$"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Columns $|X| = |Y|$")
    ax.set_ylabel(r"Column mappings $|\mathcal{M}(X, Y)|$")
    fig.tight_layout()
    st.save(fig, "search_space_log", full_width=False)


def pair_stats(corpus):
    run = load_wide(corpus)
    return pd.DataFrame({"r_id": run.r_id, "s_id": run.s_id,
                         "cells": run.r_rows * run.r_cols + run.s_rows * run.s_cols,
                         "seeds": run.seeds_row + run.seeds_col, "a%": run.ground_truth})


def median_mark(ax, value, text):
    ax.axvline(value, color=st.INK_2, lw=0.6, ls=":", zorder=3)
    ax.annotate(text, xy=(value, 1), xycoords=("data", "axes fraction"), xytext=(2, -1),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=st.INK_2)


def tables_hist(stats):
    meta = pd.read_csv(data.ROOT / "data" / "metadata.csv.gz")
    fig, axes = st.plt.subplots(2, 2, figsize=st.figsize(1.0, 0.62), sharex="col", sharey=True)
    hi = 25000
    edges = np.unique(np.round(10 ** np.arange(0, np.log10(hi) + 0.25, 0.25))) - 0.5
    for r, (key, name) in enumerate(CORPORA):
        corpus = meta[meta.dataset == key].drop_duplicates("_id").set_index("_id")
        ids = pd.unique(pd.concat([stats[key].r_id, stats[key].s_id]))
        bench = corpus.loc[corpus.index.intersection(ids)]
        for c, (col, xlabel) in enumerate([("num_columns", "Columns per table"), ("num_rows", "Rows per table")]):
            ax = axes[r, c]
            ax.hist(corpus[col].clip(upper=hi - 1), bins=edges, weights=np.full(len(corpus), 1 / len(corpus)),
                    color=st.FILL, edgecolor="white", linewidth=0.4, label="All tables of the corpus")
            ax.hist(bench[col].clip(upper=hi - 1), bins=edges, weights=np.full(len(bench), 1 / len(bench)),
                    histtype="step", color=st.INK, lw=1.0, label="Tables in the evaluation set")
            st.log_x(ax, [1, 10, 100, 1000, 10000])
            ax.xaxis.set_major_formatter(K_FMT)
            ax.set_xlim(0.5, edges[-1])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.grid(axis="x", visible=False)
            med = bench[col].median()
            median_mark(ax, med, f"{med:.0f}")
            if c == 0:
                ax.set_ylabel(f"{name}\nShare of tables")
            if r == 1:
                ax.set_xlabel(xlabel)
                st.panel_label(ax, f"({'ab'[c]})")
    axes[0, 0].set_ylim(0, axes[0, 0].get_ylim()[1] * 1.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    st.tight(fig, w_pad=2.0)
    st.save(fig, "tables_hist")


def pairs_hist(stats):
    fig, axes = st.plt.subplots(1, 3, figsize=st.figsize(1.0, 0.36), sharey=True)
    edges = np.unique(np.round(10 ** np.arange(0, 7.01, 0.25))) - 0.5
    spec = [("cells", r"$|\mathit{Cells}| = |R| \cdot |X| + |S| \cdot |Y|$", (5, 2e5), [10, 100, 1000, 10000, 100000]),
            ("seeds", r"$|\mathit{Seeds}| = |\mathit{Seeds}_{\mathit{row}}| + |\mathit{Seeds}_{\mathit{col}}|$",
             (1.5, 1e7), [10, 1000, 100000, 10000000])]
    hist = [dict(color=st.FILL, edgecolor="white", linewidth=0.4), dict(histtype="step", color=st.INK, lw=1.0)]
    for ax, (col, xlabel, xlim, ticks) in zip(axes[:2], spec):
        for i, (key, name) in enumerate(CORPORA):
            med = stats[key][col].median()
            v = stats[key][col]
            v = v[v > 0]
            ax.hist(v, bins=edges, weights=np.full(len(v), 1 / len(v)), label=name, **hist[i])
            ax.axvline(med, color=st.INK_2 if i else st.INK_3, lw=0.6, ls=":", zorder=3)
            ax.annotate(f"{med:,.0f}", xy=(med, 1 - 0.09 * i), xycoords=("data", "axes fraction"), xytext=(2, -1),
                        textcoords="offset points", ha="left", va="top", fontsize=8,
                        color=st.INK_2 if i else st.INK_3)
        st.log_x(ax, ticks)
        ax.xaxis.set_major_formatter(K_FMT)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
    ax = axes[2]
    for i, (key, name) in enumerate(CORPORA):
        v = stats[key]["a%"].dropna()
        ax.hist(v, bins=np.linspace(0, 1, 11), weights=np.full(len(v), 1 / len(v)), **hist[i])
    med = float(np.mean([stats[key]["a%"].median() for key, _ in CORPORA]))  # both round to the same percentage
    ax.axvline(med, color=st.INK_2, lw=0.6, ls=":", zorder=3)
    ax.annotate(f"{med:.0%}", xy=(med, 1), xycoords=("data", "axes fraction"), xytext=(2, -1),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=st.INK_2)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel(r"Overlap ratio $a\%$")
    axes[0].set_ylabel("Share of table pairs")
    for ax, letter in zip(axes, "abc"):
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="x", visible=False)
        st.panel_label(ax, f"({letter})")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    st.tight(fig, w_pad=1.0)
    st.save(fig, "pairs_hist")


def seed_types():
    lim = (0.7, 5e6)
    fig, axes = st.plt.subplots(1, 2, figsize=st.figsize(1.0, 0.36), sharey=True)
    for ax, (key, name), letter in zip(axes, CORPORA, "ab"):
        w = load_wide(key)
        c = np.maximum(w.seeds_col.to_numpy(float), 1)
        r = np.maximum(w.seeds_row.to_numpy(float), 1)
        ax.scatter(c, r, s=4, color=VARIANT_C["V11"], alpha=0.25 if key == "wikitables" else 0.45, lw=0)
        ax.plot(lim, lim, color=st.INK_3, lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xticks([1, 100, 10**4, 10**6])
        ax.set_yticks([1, 100, 10**4, 10**6])
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(FuncFormatter(
                lambda v, _p: f"{v:,.0f}" if v < 1e4 else rf"$10^{{{int(round(np.log10(v)))}}}$"))
            a.set_minor_formatter(NullFormatter())
        above = (w.seeds_row > w.seeds_col).mean()
        ax.text(0.86, 0.97, f"{above:.0%}", transform=ax.transAxes, ha="right", va="top", fontsize=10, color=st.INK)
        ax.text(0.98, 0.84, f"{1 - above:.0%}", transform=ax.transAxes, ha="right", va="top", fontsize=10,
                color=st.INK)
        ax.set_xlabel(r"$|\mathit{Seeds}_{\mathit{col}}|$")
        ax.set_title(name, fontsize=9, pad=4)
        st.panel_label(ax, f"({letter})")
    axes[0].set_ylabel(r"$|\mathit{Seeds}_{\mathit{row}}|$")
    st.tight(fig, w_pad=1.0)
    st.save(fig, "corpus_seed_types")


def bars(name, value, xlabel, xfmt, legend):
    """corpus_overview / corpus_outcomes: Sloth and Aragog per variant, solved / timeout / out of memory."""
    fig, axes = st.plt.subplots(1, 2, figsize=st.figsize(1.0, 0.46), sharey=True)
    bar_h, gap = 0.36, 0.42
    rows, centers, y = [], [], 0.0
    for v in VARIANTS:
        rows += [(v, SLOTH_OF[v], False, y), (v, ARAGOG_OF[v], True, y - bar_h * 1.08)]
        centers.append(y - bar_h * 0.54)
        y -= 2 * bar_h * 1.08 + gap
    for ax, (key, title) in zip(axes, CORPORA):
        df = load(key)
        status = wide(df, "status")
        for v, m, aragog, yi in rows:
            solved, tout, oom = value(df, status, m)
            ax.barh(yi, solved, height=bar_h, color=VARIANT_C[v], alpha=1.0 if aragog else st.SLOTH_ALPHA,
                    edgecolor="white", linewidth=0.6)
            ax.barh(yi, tout, left=solved, height=bar_h, color=TIMEOUT_C, edgecolor="white", linewidth=0.6)
            ax.barh(yi, oom, left=solved + tout, height=bar_h, color=OOM_C, hatch="////", edgecolor="white",
                    linewidth=0.6)
            if name == "corpus_overview":
                ax.text(solved + tout + oom, yi, f" {solved + tout + oom:.1f}", va="center", ha="left",
                        fontsize=7.5, color=st.INK)
            else:
                ax.text(solved - 0.01, yi, f"{100 * solved:.1f}%", va="center", ha="right", fontsize=7,
                        color="white" if aragog and v != "V1" else st.INK)
        if name == "corpus_overview":
            ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
        else:
            ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(xfmt)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9, pad=4)
    ys = [r[3] for r in rows]
    for ax, letter in zip(axes, "ab"):
        ax.set_ylim(min(ys) - bar_h, max(ys) + bar_h)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        st.panel_label(ax, f"({letter})")
    axes[0].set_yticks(ys, ["Aragog" if r[2] else "Sloth" for r in rows], fontsize=7.5, color=st.INK_2)
    for v, c in zip(VARIANTS, centers):
        axes[0].text(-0.36, c, f"$V_{{{v[1:]}}}$", transform=axes[0].get_yaxis_transform(), ha="right",
                     va="center", fontsize=10, color=st.INK)
    aragog = tuple(Patch(facecolor=VARIANT_C[v]) for v in VARIANTS)
    sloth = tuple(Patch(facecolor=VARIANT_C[v], alpha=st.SLOTH_ALPHA) for v in VARIANTS)
    fig.legend([aragog, sloth, Patch(facecolor=TIMEOUT_C), Patch(facecolor=OOM_C, hatch="////", edgecolor="white")],
               legend, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=3.0,
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12))
    st.tight(fig, margins=False, w_pad=1.0)
    st.save(fig, name)


def overview():
    def hours(df, status, m):
        charged, ok = wide(df, "charged_s"), wide(df, "ok").astype(bool)
        return (charged[m][ok[m]].sum() / 3600, (status[m] == "timeout").sum() * T / 3600,
                (status[m] == "oom").sum() * T / 3600)
    bars("corpus_overview", hours, "Cumulative runtime", FuncFormatter(lambda v, _p: f"{v:g} h"),
         ["Aragog", "Sloth", "timeout (600 s)", "out of memory (600 s)"])


def outcomes():
    def shares(df, status, m):
        n = len(status)
        return tuple((status[m] == s).sum() / n for s in ("ok", "timeout", "oom"))
    bars("corpus_outcomes", shares, "Share of table pairs", PercentFormatter(xmax=1, decimals=0),
         ["Aragog solved", "Sloth solved", "timeout", "out of memory"])


def runtime_over_seeds(col, xlabel, name):
    xlim, ticks = (1, 1e4), [1, 10, 100, 1000, 10**4]
    fig, axes = st.plt.subplots(1, 2, figsize=st.figsize(1.0, 0.46), sharey=True)
    grid = np.logspace(0, 4, 300)
    for ax, (key, title), letter in zip(axes, CORPORA, "ab"):
        df = load(key)
        df = df[df[col] > 0]
        for v in reversed(VARIANTS):
            for m, aragog in ((SLOTH_OF[v], False), (ARAGOG_OF[v], True)):
                sub = df[df.method == m]
                y = st.kernel(sub[col], sub.charged_s, grid, 0.5, bw=0.10)
                ax.plot(grid, y, color=VARIANT_C[v], lw=1.4 if aragog else 1.2,
                        ls=st.ARAGOG_LS if aragog else st.SLOTH_LS,
                        alpha=1.0 if aragog else st.SLOTH_ALPHA, zorder=3 if aragog else 2)
        ax.axhline(T, color=st.INK_3, lw=0.6, ls=":")
        if col == "col_seeds":
            ax.axvline(70, color=st.INK_3, lw=0.6, ls=":", zorder=1)
            ax.annotate("70 column seeds", xy=(70, 0), xycoords=("data", "axes fraction"), xytext=(3, 5),
                        textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=st.INK_2)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        st.pow10_axis(ax.xaxis)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9, pad=4)
        st.panel_label(ax, f"({letter})")
    st.log_seconds(axes[0], axis="y", lim=st.TIME_LIM_SEEDS)
    axes[0].set_ylabel("Median runtime")
    st.variant_legend(fig, extra=st.method_handles())
    st.tight(fig, w_pad=1.0)
    st.save(fig, name)


def unsolved_line(ax, df, m, x0=0.003, **kw):
    sub = df[df.method == m]
    t, n = np.sort(sub.loc[sub.ok, "time_s"].to_numpy()), len(sub)
    x = np.concatenate([[x0], np.maximum(t, x0), [T]])
    y = 1 - np.concatenate([[np.mean(t <= x0) if len(t) else 0], np.arange(1, len(t) + 1) / n, [len(t) / n]])
    ax.step(x, y, where="post", **kw)
    return y[-1]


def cdf_aragog():
    fig, axes = st.plt.subplots(1, 2, figsize=st.figsize(1.0, 0.46))
    for ax, (key, name), letter in zip(axes, CORPORA, "ab"):
        df = load(key)
        lo = 0.002 if key == "wikitables" else 0.12
        ends = [(unsolved_line(ax, df, ARAGOG_OF[v], color=VARIANT_C[v], lw=1.4, zorder=3), v) for v in VARIANTS]
        last = None
        for y, v in sorted(ends, reverse=True):
            pos = y if last is None else min(y, last / (1.08 / lo) ** 0.075)
            ax.annotate(f"{y:.1%}", xy=(600, y), xytext=(600, pos), textcoords="data", ha="right", va="bottom",
                        fontsize=7.5, color=st.INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
            last = pos
        st.log_seconds(ax, lim=st.TIME_LIM_CDF)
        ax.set_yscale("log")
        ax.set_ylim(lo, 1.08)
        ax.set_yticks([0.005, 0.01, 0.05, 0.1, 0.5, 1] if key == "wikitables" else [0.2, 0.3, 0.5, 1])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{100 * v:g}%"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Runtime $t$")
        ax.set_title(name, fontsize=9, pad=4)
        st.panel_label(ax, f"({letter})")
    axes[0].set_ylabel("Table pairs not solved within $t$")
    st.variant_legend(fig)
    st.tight(fig, w_pad=1.0)
    st.save(fig, "corpus_cdf_aragog")


def phase_seconds(w, m):
    """Seconds per phase; a run cut off by the time limit gets the rest of its 600 s in the phase it was in."""
    ok = w("ok")[m].astype(bool)
    seed = (w("seed_ms")[m] / 1000).where(ok | w("seed_ms")[m].notna(), T).fillna(0)
    graph = w("graph_ms")[m] / 1000
    mewc = w("solve_ms")[m] / 1000
    cut_in_graph = ~ok & graph.isna()
    graph = graph.where(~cut_in_graph, T - seed)
    mewc = mewc.where(ok, (T - seed - graph).clip(lower=0)).where(~cut_in_graph)
    return seed, graph.fillna(0), mewc


def phase_bars():
    colors = [st.FILL, st.INK_3, st.INK_1]
    fig, axes = st.plt.subplots(1, 2, figsize=st.figsize(1.0, 0.5), sharey=True)
    ys = list(range(len(VARIANTS)))[::-1]
    bh = 0.26
    for ax, (key, name), letter in zip(axes, CORPORA, "ab"):
        df = load(key)
        for v, y in zip(VARIANTS, ys):
            seed, graph, mewc = phase_seconds(lambda k: wide(df, k), ARAGOG_OF[v])
            for i, val in enumerate((seed.sum() / 3600, graph.sum() / 3600, np.nansum(mewc) / 3600)):
                yi = y + (1 - i) * bh
                ax.barh(yi, val, height=bh * 0.92, color=colors[i], edgecolor="white", linewidth=0.4)
                ax.text(val, yi, f" {val:.1f}", va="center", ha="left", fontsize=6.5, color=st.INK)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x:g} h"))
        ax.set_xlabel("Cumulative runtime")
        ax.set_title(name, fontsize=9, pad=4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        st.panel_label(ax, f"({letter})")
    axes[0].set_yticks(ys, [f"$V_{{{v[1:]}}}$" for v in VARIANTS], fontsize=10)
    fig.legend([Patch(facecolor=c) for c in colors],
               ["Computing the seeds", "Constructing the graph", "Searching with MewCat"],
               handlelength=2.0, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    st.tight(fig, margins=False, w_pad=1.0)
    st.save(fig, "corpus_phase_bars")


if __name__ == "__main__":
    search_space()
    stats = {key: pair_stats(key) for key, _ in CORPORA}
    tables_hist(stats)
    pairs_hist(stats)
    seed_types()
    overview()
    outcomes()
    runtime_over_seeds("col_seeds", r"$|\mathit{Seeds}_{\mathit{col}}|$", "corpus_col_seeds")
    runtime_over_seeds("seeds", r"$|\mathit{Seeds}| = |\mathit{Seeds}_{\mathit{row}}| + |\mathit{Seeds}_{\mathit{col}}|$",
                       "corpus_seeds")
    cdf_aragog()
    phase_bars()
