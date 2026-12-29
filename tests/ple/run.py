# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Exercise the CPU loader and compare every score, using only small generated files."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import generate


def run(check, scratch, *, large=False, rejects_only=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("JANAS_")}
    env.update(JANAS_GPU="0", JANAS_NPU="0", JANAS_PLE_RAM="0", OMP_NUM_THREADS="1")
    errors = []
    for fault in ("signed", "wrapped", "nul", "conflict"):
        if fault in ("signed", "wrapped"):
            fixture = scratch / f"{fault}.jns"
            fixture.write_bytes(generate.generate("q1", fault))
            expected = "n-gram embeddings: head ranges"
        else:
            fixture = generate.split(scratch / fault, "q1", fault)
            expected = "Q1_0 PLE requires qwen4exp"
        result = subprocess.run([check, fixture, "reject", expected], env=env)
        if result.returncode:
            errors.append(f"{fault} (exit {result.returncode})")
    if errors:
        raise SystemExit("Incorrect handling of invalid metadata: " + ", ".join(errors))
    if rejects_only:
        return

    if large:
        generate.ROWS = 262144
    for fmt in ("lamq", "iq4nl", "q1"):
        reference = None
        fixtures = [scratch / f"{fmt}.jns"]
        fixtures[0].write_bytes(generate.generate(fmt))
        if fmt != "lamq":
            fixtures.append(generate.split(scratch / fmt, fmt))
        for fixture in fixtures:
            for label, ram, sparse in (("disk", "0", None), ("off", "0", "0"),
                                        ("ram", "1", "1")):
                settings = dict(env, JANAS_PLE_RAM=ram)
                if sparse is not None:
                    settings["JANAS_PLE_SPARSE"] = sparse
                out = scratch / f"{fixture.name}.{label}.bin"
                print(f"{fixture.name} {label}", flush=True)
                subprocess.run([check, fixture, fmt, out], env=settings, check=True)
                scores = out.read_bytes()
                if len(scores) != 3 * generate.VOCAB * 4:
                    raise SystemExit(f"{out.name}: wrong score count")
                if reference is not None and scores != reference:
                    raise SystemExit(f"{out.name}: logits differ")
                reference = scores
        print(f"{fmt}: all {3 * generate.VOCAB} scores identical per run", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", type=Path, help="path to the compiled tests/ple/check.c")
    parser.add_argument("--large", action="store_true", help="use 262144 rows for larger deltas")
    parser.add_argument("--rejects-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="janas-ple-") as work:
        run(args.check.resolve(strict=True), Path(work), large=args.large,
            rejects_only=args.rejects_only)
    print("PLE integration: ok")
