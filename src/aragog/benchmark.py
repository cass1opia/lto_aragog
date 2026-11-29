"""Runs Aragog and Sloth on table pairs, each run in a fresh process with a time limit.

    uv run aragog-benchmark pairs/wikitables.csv results/run.csv --workers 16 --timeout 600
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import resource
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import lto_davide
import pandas as pd
import sloth
import sloth.variables

from . import aragog

TABLES = Path(os.environ.get("LTO_TABLES", "data/tables"))
ARAGOG = {
    "lto_unconstrained_mewcat": {},
    "lto_column_order_mewcat": {"column": "order"},
    "lto_row_order_mewcat": {"row": "order"},
    "lto_column_row_order_mewcat": {"column": "order", "row": "order"},
}
SLOTH = {  # Lupo's Sloth: (rows, columns)
    "lto_davide_mapping_none_ordered_exact": ("none", "ordered"),
    "lto_davide_mapping_ordered_none_exact": ("ordered", "none"),
    "lto_davide_mapping_ordered_ordered_exact": ("ordered", "ordered"),
}
GRAPH_FIELDS = ["seeds_row", "seeds_col", "edges_row_free", "edges_col_free", "edges_row", "edges_col",
                "edges_value", "seed_ms", "graph_ms", "solve_ms", "mewcat_branches"]


def sloth_exact(a, b, timeout):
    sloth.variables.run_approximate = False
    return sloth.find_overlap(a, b, timeout_e=timeout)


def methods(timeout, lupo_seed_timeout=None):
    lupo = dict(method="mapping", run_approximate=False, timeout_e=timeout)
    if lupo_seed_timeout:
        lupo["timeout_s"] = lupo_seed_timeout
    return {
        **{name: partial(aragog.aragog, **c) for name, c in ARAGOG.items()},
        "sloth_exact": partial(sloth_exact, timeout=timeout),
        **{name: partial(lto_davide.find_overlap, row_constraint=r, col_constraint=c, **lupo)
           for name, (r, c) in SLOTH.items()},
    }


def to_grid(df: pd.DataFrame) -> pd.DataFrame:
    header = [re.sub(r"\.\d+$", "", str(name)) for name in df.columns]
    body = df.copy()
    body.columns = range(df.shape[1])
    grid = body if len(set(header)) <= 1 else pd.concat([pd.DataFrame([header]), body], ignore_index=True)
    return grid.map(lambda v: "nan" if pd.isna(v) else str(v))


def overlap_ratio(overlap, a, b) -> float:
    smaller = min(a.shape[0] * a.shape[1], b.shape[0] * b.shape[1])
    return overlap.shape[0] * overlap.shape[1] / smaller if smaller else 0.0


def child(queue, fn, a, b, sink):
    try:
        if sink:
            aragog.SINK = open(sink, "w")
        t0 = time.perf_counter()
        overlap = fn(a, b)
        algo_ms = (time.perf_counter() - t0) * 1000
        mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)
        queue.put(("ok", overlap_ratio(overlap, a, b), mem_mb, algo_ms, dict(aragog.STATS)))
    except Exception as e:
        queue.put(("error", str(e)))


def measure(name, fn, a, b, timeout) -> dict:
    sink = None
    if name in ARAGOG:
        fd, sink = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    start = time.time()
    proc = ctx.Process(target=child, args=(queue, fn, a, b, sink))
    proc.start()
    proc.join(timeout)
    out = dict(status="ok", pred=0.0, mem_mb=0, error_msg="", algo_ms="")
    stats = {}
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
        out["status"] = "timeout"
    elif proc.exitcode and proc.exitcode < 0:
        sig = -proc.exitcode
        out["status"] = {signal.SIGKILL: "oom", signal.SIGFPE: "fpe"}.get(sig, f"sig{sig}")
    elif queue.empty():
        out.update(status="error", error_msg=f"no result from child (exit code {proc.exitcode})")
    else:
        r = queue.get_nowait()
        if r[0] == "ok":
            out.update(pred=r[1], mem_mb=r[2], algo_ms=round(r[3], 3))
            stats = r[4]
        else:
            out.update(status="error", error_msg=r[1][:500])
    out["elapsed_ms"] = round((time.time() - start) * 1000, 3)
    if sink:
        side = {}
        for line in Path(sink).read_text().splitlines():
            try:
                side.update(json.loads(line))
            except json.JSONDecodeError:
                pass
        os.unlink(sink)
        stats = {**side, **stats}
        out.update({f: round(v, 3) if isinstance(v, float) else v for f in GRAPH_FIELDS if (v := stats.get(f, "")) != ""})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", help="CSV with idx, r_id, s_id")
    p.add_argument("output", help="result CSV; the runs are journaled next to it in <output>.runs.jsonl")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--methods", help="comma-separated subset, default all eight")
    p.add_argument("--lupo-seed-timeout", type=int, help="seed timeout of Lupo's Sloth, default its own 10 s")
    args = p.parse_args()

    pairs = pd.read_csv(args.pairs)
    todo = methods(args.timeout, args.lupo_seed_timeout)
    if args.methods:
        todo = {m: todo[m] for m in args.methods.split(",")}
    out = Path(args.output)
    journal = out.with_suffix(".runs.jsonl")
    done = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            rec = json.loads(line)
            done.add((rec["idx"], rec["algo"]))
    lock = threading.Lock()
    log = open(journal, "a")

    def write(idx, algo, fields):
        with lock:
            log.write(json.dumps({"idx": idx, "algo": algo, "fields": fields}) + "\n")
            log.flush()

    def run_pair(pair):
        missing = [m for m in todo if (pair.idx, m) not in done]
        if not missing:
            return
        a = to_grid(pd.read_csv(TABLES / pair.r_id, low_memory=False))
        b = to_grid(pd.read_csv(TABLES / pair.s_id, low_memory=False))
        write(pair.idx, "pair", dict(r_rows=a.shape[0], r_cols=a.shape[1], s_rows=b.shape[0], s_cols=b.shape[1]))
        for m in missing:
            fields = measure(m, todo[m], a, b, args.timeout)
            write(pair.idx, m, {f"{k}_{m}": v for k, v in fields.items()})
            print(f"{pair.idx} {m} {fields['status']} {fields['elapsed_ms'] / 1000:.1f} s", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run_pair, pairs.itertuples()))
    log.close()

    rows = {}
    for line in journal.read_text().splitlines():
        rec = json.loads(line)
        rows.setdefault(rec["idx"], {"idx": rec["idx"]}).update(rec["fields"])
    res = pairs.rename(columns={"a%": "ground_truth"}).merge(pd.DataFrame(rows.values()), on="idx")
    res.to_csv(out, index=False)
    print(f"{len(res)} pairs -> {out}")


if __name__ == "__main__":
    main()
