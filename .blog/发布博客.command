#!/bin/zsh
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "  Green 个人博客 · 发布前检查与原生导出发布"
echo "=========================================="
echo ""

if ! node src/build.mjs release; then
  echo ""
  echo "发布未执行，请根据上方提示处理后重试。"
fi

echo ""
read -k 1 "?按任意键关闭窗口..."
echo ""
