#!/bin/bash
# Run one analysis script with the resumable participant bootstrap; repeat until it prints DONE.
cd "$(dirname "$0")"
export KASINA_BOOT_CACHE=results/_boot_cache KASINA_BOOT_BUDGET=${BUDGET:-150}
timeout 178 python3 "$1.py" > "results/_boot_cache/log_$1.txt" 2>&1
e=$?
if [ $e = 0 ]; then echo "DONE $1"; else echo "CONTINUE $1 (exit $e)"; tail -1 "results/_boot_cache/log_$1.txt"; fi
