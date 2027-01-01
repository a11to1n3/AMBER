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
  tmp_jar="$(mktemp "$CACHE/tla2tools.jar.download.XXXXXX")"
  trap 'rm -f "$tmp_jar"' EXIT
  curl -fsSL -o "$tmp_jar" "$TLC_URL"
  mv -f "$tmp_jar" "$JAR"
  trap - EXIT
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
