#!/bin/sh
set -eu

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

for arg in "$@"; do
    case "$arg" in
        --resume|--resume=*)
            exec uv run --project "$project_dir" --no-dev epd-anneal --batch --metropolis "$@"
            ;;
    esac
done

exec uv run --project "$project_dir" --no-dev epd-anneal \
    --importance-sample --temperature 0.01 \
    --batch --blue-noise-proposals --metropolis --stochastic-weights \
    "$@"
