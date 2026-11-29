from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 600
ARAGOG = ["lto_unconstrained_mewcat", "lto_column_order_mewcat", "lto_row_order_mewcat",
          "lto_column_row_order_mewcat"]
SLOTH = ["sloth_exact", "lto_davide_mapping_none_ordered_exact", "lto_davide_mapping_ordered_none_exact",
         "lto_davide_mapping_ordered_ordered_exact"]
ARAGOG_OF = dict(zip(["V1", "V3", "V9", "V11"], ARAGOG))
SLOTH_OF = dict(zip(["V1", "V3", "V9", "V11"], SLOTH))
GRAPH = ["seeds_row", "seeds_col", "edges_row_free", "edges_col_free", "edges_row", "edges_col", "edges_value",
         "seed_ms", "graph_ms", "solve_ms", "mewcat_branches"]
CORPORA = [("wikitables", "WikiTables"), ("gittables", "GitTables")]


def load_wide(corpus):
    """One row per table pair. net_ms is the runtime without process start (algo_ms for new runs)."""
    run = pd.read_csv(ROOT / "results" / f"{corpus}.csv")
    for m in ARAGOG + SLOTH:
        if f"net_ms_{m}" not in run:
            run[f"net_ms_{m}"] = run[f"algo_ms_{m}"]
    if "seeds_row" not in run:
        for s in ("seeds_row", "seeds_col"):
            run[s] = run[[f"{s}_{a}" for a in ARAGOG]].max(axis=1)
    return run


def load(corpus):
    """One row per (table pair, method). Unsolved pairs are charged the full time limit (charged_s)."""
    run = load_wide(corpus)
    pair = pd.DataFrame({
        "idx": run.idx, "row_seeds": run.seeds_row, "col_seeds": run.seeds_col,
        "seeds": run.seeds_row + run.seeds_col,
    })
    frames = []
    for m in ARAGOG + SLOTH:
        f = pair.copy()
        f["method"] = m
        f["status"] = run[f"status_{m}"].values
        f["time_s"] = np.maximum(run[f"net_ms_{m}"].values / 1000, 0.001)
        for g in GRAPH:
            f[g] = run[f"{g}_{m}"].values if f"{g}_{m}" in run else np.nan
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["ok"] = df.status == "ok"
    df["charged_s"] = np.where(df.ok, np.minimum(df.time_s, TIMEOUT_S), TIMEOUT_S)
    return df


def wide(df, value):
    return df.pivot(index="idx", columns="method", values=value)
