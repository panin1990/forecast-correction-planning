#!/bin/bash
set -eu
bash night/safe.sh night/cem/cem.py
bash night/safe.sh night/src/extra.py ablate
bash night/safe.sh night/src/explain.py
