#!/bin/bash
# Run on the Mac: copies everything except the activation cache (~2 GB in all).
# Usage: analysis/fetch_results.sh <port> <host>   e.g. 48655 99.9.4.204
set -e
PORT=$1; HOST=$2
cd "$(dirname "$0")/.."
mkdir -p runs
rsync -az --exclude cache/ -e "ssh -p $PORT -i $HOME/.ssh/vast -o IdentitiesOnly=yes" \
    "root@$HOST:/workspace/Toy-Models/runs/qwen7b" runs/
rsync -az -e "ssh -p $PORT -i $HOME/.ssh/vast -o IdentitiesOnly=yes" \
    "root@$HOST:/workspace/Toy-Models/runs/qwen7b/cache/unembed*" runs/qwen7b/cache/ 2>/dev/null || true
du -sh runs/qwen7b
