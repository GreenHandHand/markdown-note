#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "  Jincong 个人博客 · 发布前变更检查与发布"
echo "=========================================="
echo ""

node src/build.mjs release

echo ""
read -k 1 "?按任意键关闭窗口..."
echo ""
