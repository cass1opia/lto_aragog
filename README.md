# Aragog

Code and data of the master thesis *Largest Table Overlap under Order Constraints* (Adrian Schmidt, HPI, 2026).
Aragog finds the largest overlap of two tables under order constraints as a maximum edge-weighted clique, solved
with [MEWCat](https://github.com/cass1opia/MEWCat). It is compared with [Sloth](https://github.com/cass1opia/sloth)
and its constrained extension by Davide Lupo ([sloth_constrained](https://github.com/cass1opia/sloth_constrained)).

## Setup

Needs [uv](https://docs.astral.sh/uv/), a C++ compiler and CMake (MEWCat is built on install).

```bash
uv sync
```

## Figures

```bash
uv run python figures/make_figures.py
```

Builds every figure of the thesis from `results/` into `figures/out/`.

## Benchmark

```bash
uv run aragog-benchmark pairs/wikitables.csv results/wikitables_rerun.csv --workers 16 --timeout 600
```

Every run (table pair × method) runs in a fresh process with a limit of 600 s. A run that is killed by the
operating system counts as out of memory. On a SLURM cluster: `sbatch cluster/benchmark.sbatch <pairs> <output>`.
The thesis used one node with an AMD EPYC 7742, 480 GB memory and 16 runs in parallel.

## Contents

| Path | |
|---|---|
| `src/aragog/aragog.py` | Aragog: seeds, association graph, MEWCat |
| `src/aragog/benchmark.py` | the eight methods and the benchmark runner |
| `pairs/` | the 5,000 WikiTables and 1,000 GitTables table pairs (test split) |
| `data/tables/` | the 7,332 tables of these table pairs |
| `data/metadata.csv.gz` | size of every table of both corpora |
| `results/` | results of the thesis, one row per table pair |
| `figures/` | figure scripts |

## Methods

| Variant | Aragog | Sloth |
|---|---|---|
| $V_1$ (free, free) | `lto_unconstrained_mewcat` | `sloth_exact` |
| $V_3$ (ord, free) | `lto_column_order_mewcat` | `lto_davide_mapping_none_ordered_exact` |
| $V_9$ (free, ord) | `lto_row_order_mewcat` | `lto_davide_mapping_ordered_none_exact` |
| $V_{11}$ (ord, ord) | `lto_column_row_order_mewcat` | `lto_davide_mapping_ordered_ordered_exact` |

(columns, rows); ord = order constraint.

## Results

Per method: `status` (ok, timeout, oom), `pred` (overlap ratio), `elapsed_ms` (wall time incl. process start),
`algo_ms` (runtime inside the process), `net_ms` (runtime used in the thesis) and, for Aragog, the size of the
graph and the time of each phase.

- `wikitables.csv` merges runs with the same setup. For Sloth (free, free) and Sloth (ord, ord), solved table pairs
  above 1 s that were not measured again keep the estimate `elapsed_ms` − 1.29 s as `net_ms`.
- `gittables.csv`: Lupo's Sloth stops its seed search after 10 s and then returns an empty overlap as solved. The
  table pairs where this happened were run again with `--lupo-seed-timeout 600`.

The tables come from WikiTables (Wikipedia, CC BY-SA) and GitTables (CC BY 4.0).
