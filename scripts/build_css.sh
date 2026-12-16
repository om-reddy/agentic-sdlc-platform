#!/usr/bin/env bash
# Build the dashboard's CSS with the Tailwind CSS standalone CLI (no Node.js project needed).
#
#   Source (edit this):      src/agentic_sdlc/web/styles/app.css
#   Output (do not edit):    src/agentic_sdlc/web/static/css/app.css   (minified, committed)
#
# Usage:
#   scripts/build_css.sh            build once
#   scripts/build_css.sh --watch    rebuild automatically while editing templates
#
# The minified output is committed on purpose (a documented exception to "do not commit
# generated files"), so the app can be deployed without downloading build tools. Re-run this
# script and commit the result whenever templates or the source CSS change.
#
# Security: the CLI binary is pinned to one version, downloaded from Tailwind's official
# GitHub release, and verified against the release's published SHA-256 checksums before use.
set -euo pipefail

TAILWIND_VERSION="v4.3.5"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="$ROOT/src/agentic_sdlc/web/styles/app.css"
OUTPUT="$ROOT/src/agentic_sdlc/web/static/css/app.css"
TOOLS_DIR="$ROOT/.tools"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)             PLATFORM="macos-arm64" ;;
  Darwin-x86_64)            PLATFORM="macos-x64" ;;
  Linux-x86_64)             PLATFORM="linux-x64" ;;
  Linux-aarch64|Linux-arm64) PLATFORM="linux-arm64" ;;
  *) echo "Unsupported platform: $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

ASSET="tailwindcss-$PLATFORM"
BIN="$TOOLS_DIR/$ASSET-$TAILWIND_VERSION"
RELEASE_URL="https://github.com/tailwindlabs/tailwindcss/releases/download/$TAILWIND_VERSION"

if [[ ! -x "$BIN" ]]; then
  echo "Downloading Tailwind CSS $TAILWIND_VERSION ($PLATFORM)..."
  mkdir -p "$TOOLS_DIR"
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL "$RELEASE_URL/$ASSET" -o "$tmp/$ASSET"
  curl -fsSL "$RELEASE_URL/sha256sums.txt" -o "$tmp/sha256sums.txt"

  expected="$(awk -v asset="$ASSET" '$2 ~ ("(^|/)" asset "$") {print $1}' "$tmp/sha256sums.txt")"
  actual="$(shasum -a 256 "$tmp/$ASSET" | awk '{print $1}')"
  if [[ -z "$expected" || "$expected" != "$actual" ]]; then
    echo "Checksum verification FAILED for $ASSET (expected '$expected', got '$actual')." >&2
    exit 1
  fi
  echo "Checksum verified: $actual"
  chmod +x "$tmp/$ASSET"
  mv "$tmp/$ASSET" "$BIN"
fi

"$BIN" --input "$INPUT" --output "$OUTPUT" --minify "$@"
