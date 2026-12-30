#!/bin/sh
# Rebuild everything from public data. Needs about 1 GB of disk. Finished downloads are reused.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
for s in 00_pick_pilot 01_fetch 02_satellite 03_osm 04_table 05_model 06_estimate check_stability 08_finance 07_map_data; do
  echo "== $s"; .venv/bin/python pipeline/$s.py
done
echo "Done. Open docs/index.html"
