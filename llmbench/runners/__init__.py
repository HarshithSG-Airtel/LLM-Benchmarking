"""Benchmark registry: name -> class."""
from llmbench.runners.bfcl import BFCL
from llmbench.runners.ifeval import IFEval
from llmbench.runners.livecodebench import LiveCodeBench
from llmbench.runners.long_context import LongContextNIAH
from llmbench.runners.mcq_math import AIME, GPQADiamond, MMLUPro
from llmbench.runners.mm_telco import MMTelco
from llmbench.runners.perf import Perf

REGISTRY = {c.name: c for c in [LiveCodeBench, BFCL, GPQADiamond, AIME, MMLUPro, IFEval,
                                 LongContextNIAH, MMTelco, Perf]}
