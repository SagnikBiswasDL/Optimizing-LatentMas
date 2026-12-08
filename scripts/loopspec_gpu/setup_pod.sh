#!/bin/bash
# Rebuild the DeltaExit-enabled LoopSpec environment on a fresh pod.
set -e
export PATH=$HOME/.local/bin:/usr/local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
ln -sf $(command -v uv) /usr/local/bin/uv 2>/dev/null || true
mkdir -p /root/work && cd /root/work
[ -d loopspec ] || git clone -q https://github.com/kaist-flexml-lab/loopspec.git
cd loopspec
git checkout -q 41aa710ed7c9ce908cffa03597be5d1df19d7b56
uv sync --locked --no-dev
uv run --locked --no-dev python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ByteDance/Ouro-1.4B', revision='574fa66cb8bf5abdc979642d01cf2b79b16bfab1', local_dir='models/Ouro-1.4B')"
git apply /workspace/deltaexit/patch/server_hooks.diff
cp /workspace/deltaexit/patch/deltaexit.py sglang_recurrent/loopspec/deltaexit.py
git status --short
echo "SETUP_DONE $(date -u +%FT%TZ)"
