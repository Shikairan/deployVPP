#!/usr/bin/env bash
# 从 paths.yaml 的 annotation.traindata_json 同步 normalization_bounds.json
set -euo pipefail
CONF_ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC=$(python3 -c "
import yaml
from pathlib import Path
p = Path('$CONF_ROOT/paths.yaml')
data = yaml.safe_load(p.read_text())
print(data['annotation']['traindata_json'])
")
DST="$CONF_ROOT/normalization_bounds.json"
cp "$SRC" "$DST"
echo "Synced bounds: $SRC -> $DST"
