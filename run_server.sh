#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 build.py --offline
exec python3 -m http.server "${PORT:-8766}" --bind 127.0.0.1
