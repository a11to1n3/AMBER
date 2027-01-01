#!/usr/bin/env bash
# One command: check the real Model, then TLC on the TLA+ model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
SKILL="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="${AMBR_TLC_CACHE:-/tmp/ambr-tlc}"
JAR="$CACHE/tla2tools.jar"
TLC_URL="https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar"

cd "$ROOT"
python3 "$SKILL/scripts/check_code.py"

mkdir -p "$CACHE"
if [[ ! -f "$JAR" ]]; then
  curl -fsSL -o "$JAR" "$TLC_URL"
fi

WORKDIR="$(mktemp -d /tmp/ambr-tlc-run.XXXXXX)"
cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT
cp "$SKILL/tla/PopulationStaging.tla" "$SKILL/tla/PopulationStaging.cfg" "$WORKDIR/"
(
  cd "$WORKDIR"
  java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -deadlock -config PopulationStaging.cfg PopulationStaging.tla
)
echo "PASS: TLC Inv on PopulationStaging"
