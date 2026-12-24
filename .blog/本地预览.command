#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "  Jincong 个人博客 · 本地静态预览 (8790)"
echo "=========================================="
echo ""

node src/build.mjs preview --port 8790
