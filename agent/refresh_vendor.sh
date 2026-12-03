#!/usr/bin/env bash
# Report drift between our vendored finagent/ and the pinned upstream commit.
# Does not modify anything — review the diff, then copy deliberately.
set -euo pipefail

SHA="1747cc18db3fe2639af12defc80e138c51a625c0"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Fetching TradeMaster @ ${SHA:0:8} ..."
curl -sL "https://github.com/TradeMaster-NTU/TradeMaster/archive/${SHA}.tar.gz" \
  | tar xz -C "$TMP"

UP="$TMP/TradeMaster-${SHA}/finagent"
[ -d "$UP" ] || { echo "ERROR: finagent/ not found in upstream archive"; exit 1; }

if diff -rq "$UP" "$HERE/finagent" --exclude=__pycache__ >/dev/null 2>&1; then
  echo "OK: vendored finagent/ is identical to upstream @ ${SHA:0:8}"
else
  echo "DRIFT detected (upstream < | ours >):"
  diff -r "$UP" "$HERE/finagent" --exclude=__pycache__ || true
fi
