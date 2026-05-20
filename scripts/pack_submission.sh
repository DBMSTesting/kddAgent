#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/pack_submission.sh team0042 3
# Produces team0042_v3.tar.gz and builds image team0042:v3 (official naming per competition rules).
#
# If plain `docker` needs root on your machine, either:
#   - run this script in a terminal (it falls back to `sudo docker` when `docker info` fails), or
#   - force: DOCKER_CMD="sudo docker" ./scripts/pack_submission.sh team0042 3
#
# Optional override:
#   OUTPUT_DIR=/tmp ./scripts/pack_submission.sh team0042 3

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

docker_cmd() {
  if [[ -n "${DOCKER_CMD:-}" ]]; then
    echo "${DOCKER_CMD}"
    return
  fi
  if docker info >/dev/null 2>&1; then
    echo "docker"
    return
  fi
  if sudo -n docker info >/dev/null 2>&1; then
    echo "sudo -n docker"
    return
  fi
  echo "sudo docker"
}

DOCKER=( $(docker_cmd) )
echo "Using Docker CLI: ${DOCKER[*]}" >&2

TEAM_ID="${1:?usage: $0 <team_id> <version_number> e.g. team0042 3}"
VER_RAW="${2:?usage: $0 <team_id> <version_number>}"

if [[ ! "$TEAM_ID" =~ ^team[0-9]+$ ]]; then
  echo "Warning: team_id usually looks like team0042; got: $TEAM_ID" >&2
fi

VER_TAG="v${VER_RAW}"
IMAGE="${TEAM_ID}:${VER_TAG}"
ARCHIVE="${TEAM_ID}_${VER_TAG}.tar.gz"
OUT_DIR="${OUTPUT_DIR:-$ROOT}"

echo "Building $IMAGE ..."
"${DOCKER[@]}" build --platform=linux/amd64 -t "$IMAGE" .

echo "Saving $OUT_DIR/$ARCHIVE (use docker save, not docker export) ..."
mkdir -p "$OUT_DIR"
"${DOCKER[@]}" save "$IMAGE" | gzip > "$OUT_DIR/$ARCHIVE"

ls -lh "$OUT_DIR/$ARCHIVE"
echo "Done. Upload $ARCHIVE to Google Drive and send the link per competition instructions."
