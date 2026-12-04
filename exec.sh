#!/usr/bin/env bash
# Shell (or command) inside the running container.
set -euo pipefail
if [ $# -eq 0 ]; then set -- bash; fi
docker exec -it "${NAME:-ra_avs}" "$@"
