#!/usr/bin/env bash
# 从训练 annotation 同步 normalization_bounds.json
set -euo pipefail
CONF_ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="${BOUNDS_SRC:-/home/data/vpp/annotation_all/xhand_tasknew20260625_interval2/traindata.json}"
DST="$CONF_ROOT/normalization_bounds.json"
cp "$SRC" "$DST"
echo "Synced bounds: $SRC -> $DST"
