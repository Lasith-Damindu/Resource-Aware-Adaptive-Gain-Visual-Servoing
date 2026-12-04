#!/usr/bin/env bash
# Build the image. Extra args go to docker build, e.g. --build-arg INSTALL_BASELINES=true
set -euo pipefail
cd "$(dirname "$0")"
docker build --rm -t "${IMAGE:-ra_avs:jazzy}" -f Dockerfile "$@" .
