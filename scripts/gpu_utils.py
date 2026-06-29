"""
Shared GPU policy: system must stay on GPU. FAISS CPU fallback is not allowed unless explicitly permitted.
"""
from __future__ import annotations

import os
import sys


def require_faiss_gpu_on_failure():
    """
    Call this when FAISS GPU transfer fails. If ALLOW_CPU_FAISS is not set to '1',
    exit with a clear message. Otherwise the caller may fall back to CPU (with a warning).
    """
    if os.environ.get("ALLOW_CPU_FAISS") == "1":
        return  # caller may fall back to CPU
    msg = (
        "[FATAL] FAISS GPU is required. The system is configured to stay on GPU.\n"
        "  - Install faiss-gpu (e.g. conda install -c pytorch -c nvidia faiss-gpu).\n"
        "  - To allow CPU FAISS only after explicit permission, set: ALLOW_CPU_FAISS=1\n"
        "  - Then re-run your command."
    )
    print(msg, file=sys.stderr)
    sys.exit(1)
