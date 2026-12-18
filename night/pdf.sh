#!/bin/bash
set -eu
folder=night/reports
mkdir -p "$folder/cache"
name=$1;shift
pandoc "$@" -s -t latex -V mainfont=Arial -V monofont=Menlo -V geometry:margin=18mm -V papersize=a4 -V colorlinks=true -V fontsize=11pt -o "$folder/cache/$name.tex"
sed -i '' "s|{night/reports/|{$PWD/night/reports/|g" "$folder/cache/$name.tex"
tectonic --only-cached -Z continue-on-errors --outdir "$folder" "$folder/cache/$name.tex" >"$folder/cache/$name.log" 2>&1
pdfinfo "$folder/$name.pdf" | head -15
