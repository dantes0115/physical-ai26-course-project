#!/usr/bin/env bash
# Build report/report.pdf (public, no names) and, if report/private/authors.tex exists,
# report/private/report_submission.pdf (names and student IDs, not in git).
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC=${TECTONIC:-$(command -v tectonic || echo "$HOME/.local/bin/tectonic")}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp report.tex "$tmp/"            # a folder without private/, so the names cannot get in
ln -s "$PWD/figures" "$tmp/figures"
mkdir "$tmp/out"
"$TECTONIC" -o "$tmp/out" "$tmp/report.tex" & public=$!
if [ -f private/authors.tex ]; then
    mkdir "$tmp/private_out"
    "$TECTONIC" -o "$tmp/private_out" report.tex
    cp "$tmp/private_out/report.pdf" private/report_submission.pdf
fi
wait "$public"
cp "$tmp/out/report.pdf" report.pdf
