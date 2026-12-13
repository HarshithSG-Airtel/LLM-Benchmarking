"""Shared config for qwen_mind."""
import os
from pathlib import Path

# Repo-anchored paths (qwen_mind/ lives inside LLM-Benchmarking/)
ROOT = Path(__file__).resolve().parent.parent
# Bulky, regenerable-or-disposable data lives on /mnt/tmp (local NVMe, WIPED on VM reboot):
# / has little free space. Tap captures are NOT regenerable -- copy anything you need to keep.
_BIG = Path(os.environ.get("QWENMIND_BIG_DIR", "/mnt/tmp/qwen_mind"))
DATA_DIR = Path(os.environ.get("QWENMIND_DATA_DIR", _BIG / "data"))
LOG_DIR = Path(os.environ.get("QWENMIND_LOG_DIR", _BIG / "logs"))
CKPT_DIR = Path(os.environ.get("QWENMIND_CKPT_DIR", _BIG / "twin_ckpt"))

# Tap
TAP_HOST = "127.0.0.1"
TAP_PORT = int(os.environ.get("QWENMIND_TAP_PORT", "8001"))
UPSTREAM = os.environ.get("QWENMIND_UPSTREAM", "http://127.0.0.1:8000/v1")
TOP_LOGPROBS_K = int(os.environ.get("QWENMIND_TOP_K", "20"))
RETENTION_DAYS = int(os.environ.get("QWENMIND_RETENTION_DAYS", "30"))

# Model / tokenizer (local NVFP4 checkpoint snapshot)
MODEL_SNAPSHOT = os.environ.get(
    "QWENMIND_MODEL_DIR",
    "/home/B0336827/.cache/huggingface/hub/models--nvidia--Qwen3.8-27B-NVFP4"
    "/snapshots/482ca0f3832238542f8f5295dde86b5f22711d80",
)
SERVED_MODEL = os.environ.get("QWENMIND_SERVED_MODEL", "nvidia/Qwen3.8-27B-NVFP4")

# Twin
TWIN_D_MODEL = int(os.environ.get("QWENMIND_TWIN_D", "512"))
TWIN_N_LAYERS = int(os.environ.get("QWENMIND_TWIN_LAYERS", "12"))
TWIN_N_HEADS = int(os.environ.get("QWENMIND_TWIN_HEADS", "8"))
TWIN_MAX_SEQ = int(os.environ.get("QWENMIND_TWIN_MAXSEQ", "16384"))

# Loss weights
W_KL = float(os.environ.get("QWENMIND_W_KL", "1.0"))
W_CE = float(os.environ.get("QWENMIND_W_CE", "0.5"))
W_INTENT = float(os.environ.get("QWENMIND_W_INTENT", "0.1"))
W_CONF = float(os.environ.get("QWENMIND_W_CONF", "0.1"))
W_EFFORT = float(os.environ.get("QWENMIND_W_EFFORT", "0.1"))

INTENT_LABELS = ["answer", "tool", "clarify", "refuse"]
