#!/usr/bin/env bash
# Reproduce every table and figure of Zarreh & Grogan (2025), Water Resources Management 39, 7263-7281.
set -euo pipefail
cd "$(dirname "$0")"

uv sync
uv run python scripts/make_tables.py
uv run python scripts/run_abm.py --calibration abm2024
uv run python scripts/run_abm.py --calibration table1
uv run python scripts/make_figures.py
uv run pytest -q
