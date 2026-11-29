import json
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import chain, combinations, count, product

import mewcat
import pandas as pd

seed_ids = count()
STATS: dict = {}
SINK = None  # open file: the benchmark keeps the phase statistics of a run that is killed


@dataclass(frozen=True, slots=True)
class Seed:  # same fields as in the measured version, so that memory use (and OOM) stays the same
    left: int
    right: int
    name: str
    left_values: pd.Series = None
    right_values: pd.Series = None
    overlap: frozenset = frozenset()
    index: int = field(default_factory=lambda: next(seed_ids))


def generate_seeds(left: pd.DataFrame, right: pd.DataFrame) -> tuple[list[Seed], list[Seed]]:
    column_seeds, row_seeds = [], []
    for i, j in product(range(left.shape[1]), range(right.shape[1])):
        a, b = left.iloc[:, i], right.iloc[:, j]
        if len(Counter(a) & Counter(b)) > 0:
            column_seeds.append(Seed(i, j, left_values=a, right_values=b, name=f"C{len(column_seeds)}"))
    for i, j in product(range(left.shape[0]), range(right.shape[0])):
        a, b = left.iloc[i, :], right.iloc[j, :]
        if len(Counter(a) & Counter(b)) > 0:
            row_seeds.append(Seed(i, j, left_values=a, right_values=b, name=f"R{len(row_seeds)}"))
    return row_seeds, column_seeds


def generate_association_graph(row_seeds, column_seeds, left, right, column, row, counts):
    left = left.to_numpy()
    right = right.to_numpy()
    row_edges, column_edges, cross_edges = set(), set(), set()

    for a, b in combinations(row_seeds, 2):
        if row == "contiguity":
            if (a.left + 1) == b.left and (a.right + 1) == b.right:
                row_edges.add((a.index, b.index, 0))
        elif row == "order":
            if a.left < b.left and a.right < b.right:
                row_edges.add((a.index, b.index, 0))
        else:
            if a.left != b.left and a.right != b.right:
                row_edges.add((a.index, b.index, 0))

    for a, b in combinations(column_seeds, 2):
        if column == "contiguity":
            if (a.left + 1) == b.left and (a.right + 1) == b.right:
                column_edges.add((a.index, b.index, 0))
        elif column == "order":
            if a.left < b.left and a.right < b.right:
                column_edges.add((a.index, b.index, 0))
        else:
            if a.left != b.left and a.right != b.right:
                column_edges.add((a.index, b.index, 0))

    for a in row_seeds:
        left_row = left[a.left]
        right_row = right[a.right]
        for b in column_seeds:
            if left_row[b.left] == right_row[b.right]:
                cross_edges.add((a.index, b.index, 1))

    counts.update(edges_row=len(row_edges), edges_col=len(column_edges), edges_value=len(cross_edges))
    return row_edges | column_edges | cross_edges


def free_pairs(seeds) -> int:
    def same(keys):
        return sum(c * (c - 1) // 2 for c in Counter(keys).values())
    n = len(seeds)
    return n * (n - 1) // 2 - same(s.left for s in seeds) - same(s.right for s in seeds)


def write_stats(stats):
    if SINK is not None:
        SINK.write(json.dumps(stats) + "\n")
        SINK.flush()


def aragog(left: pd.DataFrame, right: pd.DataFrame, column=None, row=None) -> pd.DataFrame:
    stats = {}
    t0 = time.perf_counter()
    row_seeds, column_seeds = generate_seeds(left, right)
    t1 = time.perf_counter()
    stats.update(seeds_row=len(row_seeds), seeds_col=len(column_seeds), seed_ms=(t1 - t0) * 1000,
                 edges_row_free=free_pairs(row_seeds), edges_col_free=free_pairs(column_seeds))
    if SINK is not None:
        write_stats(stats)
        t1 = time.perf_counter()
    edges = generate_association_graph(row_seeds, column_seeds, left, right, column, row, stats)
    t2 = time.perf_counter()
    stats.update(graph_ms=(t2 - t1) * 1000)
    STATS.clear()
    STATS.update(stats)
    write_stats(stats)

    t3 = time.perf_counter()
    nodes = list(chain(row_seeds, column_seeds))
    result = None
    if len(nodes) > 1:
        position = {node.index: i for i, node in enumerate(nodes)}
        result = mewcat.solve(len(nodes), [(position[u], position[v], w) for u, v, w in edges])
        clique = [nodes[i] for i in result["vertices"]]
    else:
        clique = nodes
    row_ids = {s.index for s in row_seeds}
    rows = list(dict.fromkeys(s.left for s in clique if s.index in row_ids))
    columns = list(dict.fromkeys(s.left for s in clique if s.index not in row_ids))
    overlap = left.iloc[rows, columns]
    t4 = time.perf_counter()
    STATS.update(solve_ms=(t4 - t3) * 1000, mewcat_branches=result["branch_count"] if result else 0)
    return overlap
