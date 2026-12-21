#!/usr/bin/env bash
# Local Mac helper to dispatch Colab AI Studio jobs on an on-demand GPU and auto-stop when finished.
# Usage:
#   ./local/studio.sh run L4 scripts/run_tts.py --mode custom --text "你好" --output /content/drive/MyDrive/colab-ai-studio/outputs/tts/test.wav
#   ./local/studio.sh shell A100

set -euo pipefail

CMD="${1:-help}"
GPU="${2:-L4}"
SESSION="studio-${GPU,,}"

case "$CMD" in
  run)
    shift 2
    SCRIPT_AND_ARGS="$*"
    echo "[Local] Provisioning Colab GPU ($GPU) session '$SESSION'..."
    colab new -s "$SESSION" --gpu "$GPU"
    trap 'echo "[Local] Auto-stopping session $SESSION..."; colab stop -s "$SESSION" || true' EXIT
    colab drivemount -s "$SESSION"
    colab exec -s "$SESSION" <<EOF
import os, subprocess
os.chdir("/content/drive/MyDrive/colab-ai-studio/code")
subprocess.run("python3 $SCRIPT_AND_ARGS", shell=True, check=True)
EOF
    ;;
  usage)
    colab usage
    ;;
  stop)
    colab stop --all
    ;;
  *)
    echo "Usage:"
    echo "  $0 run <T4|L4|A100|H100> <script.py> [args...]"
    echo "  $0 usage"
    echo "  $0 stop"
    ;;
esac
