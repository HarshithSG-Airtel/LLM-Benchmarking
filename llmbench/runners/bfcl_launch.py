"""Run the vendored, OFFICIAL BFCL v4 CLI against our vLLM endpoint.

Usage: python bfcl_launch.py <registry_name> <served_name> <fc|prompt> -- <bfcl args...>

Registers `<registry_name>` at runtime as an OpenAI-compatible model (no edits to
model_config.py needed per model), then hands control to `bfcl`. Endpoint comes from
OPENAI_BASE_URL / OPENAI_API_KEY (set by runners/bfcl.py).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "gorilla" / "berkeley-function-call-leaderboard"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "scripts"))   # vendored bfcl imports scripts/benchmark_progress.py

registry, served, mode = sys.argv[1:4]
assert sys.argv[4] == "--"
bfcl_args = sys.argv[5:]

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig  # noqa: E402
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler  # noqa: E402

MODEL_CONFIG_MAPPING[registry] = ModelConfig(
    model_name=served, display_name=f"{registry}", url="", org="local", license="",
    model_handler=OpenAICompletionsHandler, input_price=None, output_price=None,
    is_fc_model=(mode == "fc"), underscore_to_dot=(mode == "fc"),
)

from bfcl_eval.__main__ import cli  # noqa: E402

sys.argv = ["bfcl"] + bfcl_args
cli()
