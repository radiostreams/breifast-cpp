#!/bin/bash
# Build and install breifast_helpers into a Python venv on a machine without nix (tested on Ubuntu 24.04, gcc 13).
#
#   scripts/install-without-nix.sh <venv> [deps-prefix]
#
# The build dependencies come from scripts/deps-without-nix.sh (header-only libraries into deps-prefix, the rest
# from pip into the venv). TBB is fetched and built by meson itself, as usual.
# The wheel is built with -march=native: install it only on machines of the same CPU family as the build host.
set -eu
SRC_DIR=$(cd "$(dirname "$0")/.." && pwd)
. "$SRC_DIR/scripts/deps-without-nix.sh" "$1" "${2:-}"
$PY -m pip install --no-build-isolation "$SRC_DIR"
$PY -c "import breifast_helpers as b; print('breifast_helpers installed, spectron kernel v%d' % b.SPECTRON_KERNEL_VERSION)"
