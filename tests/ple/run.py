# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Exercise the CPU loader and compare every score, using only small generated files."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import generate


def compile_check(scratch, source="check.c", link=()):
    """Match build.sh's native x86-64 Windows CPU release flags."""
    if os.name != "nt":
        raise SystemExit("Outside Windows, pass an already compiled test executable.")
    root = Path(__file__).resolve().parents[2]
    lib = root / "lib" / "x86_64-windows-release"
    archives = [lib / name for name in ("libjanas.a", "libjanas_third.a")]
    if not all(path.is_file() for path in archives):
        raise SystemExit("Build Janas first with ./build.sh release build")
    compiler = os.environ.get("CC", "gcc")
    flags = (
        "-std=gnu11 -D_GNU_SOURCE= -Wall -Wextra -Werror -pthread "
        "-ffp-contract=off -Isrc -Iinclude -Wno-error=format-truncation "
        "-D_WIN32_WINNT=0x0A00 -D__USE_MINGW_ANSI_STDIO=1 -D_FILE_OFFSET_BITS=64 "
        "-Isrc/common/win -include src/common/win_compat.h -O2 -DNDEBUG -static"
    ).split()
    libs = (
        "-lm -lws2_32 -lbcrypt -liphlpapi -lpsapi -lshell32 -lole32 -luuid "
        "-lwevtapi -lwlanapi -ladvapi32 -lpowrprof -lcrypt32 -lsetupapi"
    ).split()
    check = scratch / f"{Path(source).stem}-ple.exe"
    subprocess.run(
        [compiler, *flags, f"tests/ple/{source}", *link, *archives, *libs, "-o", check],
        cwd=root, check=True,
    )
    return check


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
        if not large:
            shared = scratch / f"{fmt}-shared.jns"
            shared.write_bytes(generate.generate(fmt, shared=True))
            fixtures.append(shared)
        if fmt != "lamq":
            fixtures.append(generate.split(scratch / fmt, fmt))
        for fixture in fixtures:
            cases = [("disk", "0", None), ("off", "0", "0"), ("ram", "1", "1")]
            if fmt == "q1" and fixture.suffix == ".jns":
                cases.append(("unknown-npu", "0", "1"))
            for label, ram, sparse in cases:
                settings = dict(env, JANAS_PLE_RAM=ram)
                if label == "unknown-npu":
                    settings["JANAS_NPU"] = "unknown"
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
    parser.add_argument("check", type=Path, nargs="?",
                        help="compiled tests/ple/check.c (optional on Windows x64)")
    parser.add_argument("--large", action="store_true", help="use 262144 rows for larger deltas")
    parser.add_argument("--rejects-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="janas-ple-") as work:
        scratch = Path(work).resolve()
        check = args.check.resolve(strict=True) if args.check else compile_check(scratch)
        run(check, scratch, large=args.large, rejects_only=args.rejects_only)
    print("PLE integration: ok")
