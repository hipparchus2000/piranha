#!/bin/sh
cd "$(dirname "$0")" || exit 1
python3 -m piranha_host.cli --demo
python3 -m piranha_host.cli --perf
