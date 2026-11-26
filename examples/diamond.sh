#!/usr/bin/env bash
# Regenerate examples/diamond.svg, the code for the Diamond homepage with
# the Diamond logo in its centre, and measure the blur it survives.
#
# Run from anywhere with the project environment active.
set -euo pipefail

cd "$(dirname "$0")/.."

python diffraction.py https://www.diamond.ac.uk \
    --size-mm 30 --logo --check -o examples/diamond.svg
