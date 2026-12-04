#!/usr/bin/env bash
# Start the container; desktop at http://localhost:6080. The repository is mounted live.
set -euo pipefail
cd "$(dirname "$0")"
docker run -it --rm --ipc host -p "${PORT:-6080}:80" -e DISPLAY=:1 \
    -v "$(pwd):/root/RA-AVS" --name "${NAME:-ra_avs}" "${IMAGE:-ra_avs:jazzy}" "$@"
