# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Check admission and fallback through janas_llm_open with fake counters."""
import os
from pathlib import Path
import subprocess
import tempfile

import generate
from run import compile_check


def run(check, scratch):
    env = {k: v for k, v in os.environ.items() if not k.startswith("JANAS_")}
    env.update(JANAS_NPU="0", JANAS_GPU="0", JANAS_PLE_RAM="0", JANAS_IQ_FAST="0",
               JANAS_WARM="0", JANAS_PREFETCH="0", JANAS_TUNE="0", JANAS_MISS_SKIP="0",
               JANAS_CACHE_DIR=str(scratch), HOME=str(scratch))
    for fmt in ("q1", "iq4nl", "lamq"):
        path = scratch / f"guard-{fmt}.jns"
        path.write_bytes(generate.generate(fmt, chat=True))
        print(path.name, flush=True)
        subprocess.run([check, path], cwd=scratch, env=env, timeout=30, check=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="janas-admit-") as work:
        scratch = Path(work).resolve()
        hooks = ("-Wl,--wrap=janas_ple_reserve", "-Wl,--wrap=janas_budget_memory")
        run(compile_check(scratch, "guard.c", hooks), scratch)
