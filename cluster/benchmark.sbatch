#!/bin/bash
# One full node, 16 runs in parallel, 600 s per run (setup of the thesis).
#   sbatch cluster/benchmark.sbatch pairs/wikitables.csv results/wikitables_rerun.csv
#SBATCH --job-name=aragog
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=480G
#SBATCH --time=1-00:00:00
#SBATCH --output=aragog_%j.log

uv run aragog-benchmark "$1" "$2" --workers 16 --timeout 600 "${@:3}"
