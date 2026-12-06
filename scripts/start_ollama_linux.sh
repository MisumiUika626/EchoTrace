#!/usr/bin/env bash
# Foreground Linux/WSL service; no install, pull, or changes to existing processes.
set -euo pipefail
if ! command -v ollama >/dev/null 2>&1; then
    echo '找不到 Linux ollama，请将已有安装目录加入 PATH。' >&2
    exit 127
fi
export OLLAMA_HOST=127.0.0.1:11435
exec ollama serve
