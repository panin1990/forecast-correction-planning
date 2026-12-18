#!/bin/bash
set -eu
bash night/pdf.sh Summary night/reports/brief.md
bash night/pdf.sh Methods night/math/{intuition,strict}.md
bash night/pdf.sh Report night/reports/{core,robust,maps,mechanism,replication,verdict}.md night/audit/audit.md
