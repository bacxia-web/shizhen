#!/bin/zsh
set -e
cd "${0:A:h}/算法调试"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
PYTHON=python3
[[ -x .venv/bin/python ]] && PYTHON=.venv/bin/python
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    print '需要 Homebrew 的 FFmpeg。请先运行 brew install ffmpeg。'
    read '?按回车关闭。'
    exit 1
fi
if ! "$PYTHON" -c 'import flask, av, numpy, onnxruntime, faster_whisper, platform
if platform.system() == "Darwin" and platform.machine() == "arm64":
    import mlx_whisper' 2>/dev/null; then
    print '首次启动，正在为拾帧安装 Python 依赖……'
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    PYTHON=.venv/bin/python
fi
if [[ "$(uname -sm)" == "Darwin arm64" ]] && ! "$PYTHON" -c 'import mediapipe' 2>/dev/null; then
    [[ -x .venv/bin/python ]] || "$PYTHON" -m venv --system-site-packages .venv
    PYTHON=.venv/bin/python
    "$PYTHON" -m pip install -r requirements-expression.txt || print '神态模型暂不可用。继续启动完整画面选片。'
fi
exec "$PYTHON" server.py --open
