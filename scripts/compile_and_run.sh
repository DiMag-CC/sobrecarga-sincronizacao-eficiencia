#!/usr/bin/env bash
# =============================================================================
# compile_and_run.sh — Compile the C benchmark and run all configurations
#
# Produces data/raw/resultados.csv with 35 rows (7 thread configs × 5 reps)
#
# Requirements: gcc with OpenMP support
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
SRC="$PROJECT_DIR/src/benchmark/benchmark.c"
BIN="$PROJECT_DIR/src/benchmark/benchmark"
OUTPUT="$PROJECT_DIR/data/raw/resultados.csv"

echo "=== Amdahl WSL2 Benchmark ==="
echo "Project: $PROJECT_DIR"

# Compile
echo "[1/3] Compiling benchmark..."
gcc -O3 -march=native -fopenmp "$SRC" -o "$BIN" -lm
echo "      Compiled: $BIN"

# Prepare output
mkdir -p "$(dirname "$OUTPUT")"
echo "threads,repetition,time_s,seed" > "$OUTPUT"

# Thread configurations
THREADS=(1 2 4 8 11 16 22)
REPS=5
WARMUP_WAIT=30  # seconds between configurations for thermal reset

echo "[2/3] Running experiments..."
echo "       Threads: ${THREADS[*]}"
echo "       Repetitions per config: $REPS"
echo "       Warmup wait between configs: ${WARMUP_WAIT}s"

for n in "${THREADS[@]}"; do
    echo "  → n=$n threads..."
    for r in $(seq 0 $((REPS - 1))); do
        result=$("$BIN" "$n" "$r")
        echo "$result" >> "$OUTPUT"
        echo "    rep $r: $result"
    done
    if [ "$n" != "22" ]; then
        echo "    Waiting ${WARMUP_WAIT}s for thermal reset..."
        sleep "$WARMUP_WAIT"
    fi
done

echo "[3/3] Results saved to: $OUTPUT"
echo "=== Done ==="
