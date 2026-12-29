# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Check janas-memory on generated files, without any inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import generate


def run(exe, work):
    base = {k: v for k, v in os.environ.items() if not k.startswith("JANAS_")}

    reports = refusals = 0

    def query(path, *args, settings=None, invalid=False):
        nonlocal reports, refusals
        result = subprocess.run(
            [exe, path, *args, "--json"], cwd=work, capture_output=True,
            env={**base, **(settings or {})}, timeout=15,
        )
        if invalid:
            if result.returncode != 2 or result.stdout:
                raise RuntimeError(f"Expected refusal for {args}: {result}")
            refusals += 1
            return result.stderr
        if result.returncode not in (0, 3):
            raise RuntimeError(result.stderr.decode(errors="replace"))
        data = json.loads(result.stdout)
        selected = data[data["selected"]]
        assert data["estimate_only"] and selected["fits"] == (result.returncode == 0)
        for key in ("sparse", "ordinary"):
            r = data[key]
            if r is None:
                continue
            need = r["required_bytes"] + r["reserve_bytes"]
            assert r["ram_short_bytes"] == max(0, need - data["physical_available_bytes"])
            assert r["commit_short_bytes"] == max(0, need - data["commit_available_bytes"])
            assert r["fits"] == (r["ram_short_bytes"] == r["commit_short_bytes"] == 0)
        reports += 1
        return data

    def snapshot():
        return {f.name: hashlib.sha256(f.read_bytes()).digest() for f in work.iterdir()}

    cases = []
    for fmt in ("q1", "iq4nl", "lamq"):
        for shared in (False, True):
            path = work / f"{fmt}-{shared}.jns"
            path.write_bytes(generate.generate(fmt, shared=shared))
            cases.append((path, shared))
        if fmt != "lamq":
            cases.append((generate.split(work / fmt, fmt), False))
    before = snapshot()
    for path, shared in cases:
        data = query(path, "--ctx", "64", "--classes", "full", "--cache-mib", "4")
        assert data["sparse_available"] != shared
        assert data["components"]["total_slots"] == 1
        assert data["ordinary"]["cache_bytes"] == 4 << 20
        assert data["ordinary"]["slots"] == 1 and not data["ordinary"]["grouped"]
        if shared:
            assert data["selected"] == "ordinary" and data["sparse"] is None
        else:
            assert data["selected"] == "sparse"
            skipped = data["components"]["skip_bytes"]
            assert skipped == data["components"]["table_bytes"] // 4096 * 4096
            assert data["ordinary"]["fixed_bytes"] - data["sparse"]["fixed_bytes"] >= skipped
        data = query(path, "--ctx", "64", "--reserve-mib", "16777216",
                     settings={"JANAS_PLE_SPARSE": "0", "JANAS_KV": "k8v4"})
        assert data["selected"] == "ordinary" and not data["ordinary"]["fits"]
        assert data["kv"] == "k8v4"
    fixture = cases[0][0]
    assert b"no truncation" in query(fixture, "--ctx", "65", invalid=True)
    for args in (("--ctx", "0"), ("--ctx", "4294967296"), ("--cache-mib", "-1"),
                 ("--reserve-mib", "17592186044416"), ("--ctx", "32", "--ctx", "64"),
                 ("--classes", "partial"), ("--kv", "bad"), ("--json",)):
        query(fixture, *args, invalid=True)
    query(fixture, "--ctx", "64", settings={"JANAS_PLE_SPARSE": "bad"}, invalid=True)
    assert snapshot() == before
    query(fixture, "--ctx", "64", "--kv", "8", settings={"JANAS_KV": "fp16"}, invalid=True)
    query(fixture, "--ctx", "64", settings={"JANAS_ANA_FRAMES": "unused"}, invalid=True)
    query(fixture, "--ctx", "64", settings={"JANAS_LANGFIX": "unused"}, invalid=True)
    guarded = {"JANAS_COMMIT_GUARD": "1", "JANAS_GPU": "0", "JANAS_NPU": "0"}
    pages = {"JANAS_EXPERT_DYNAMIC": "1"}
    assert b"JANAS_COMMIT_GUARD" in query(fixture, settings=pages, invalid=True)
    assert b"JANAS_EXPERT_DYNAMIC" in query(
        fixture, settings={**guarded, "JANAS_EXPERT_DYNAMIC": "auto"}, invalid=True
    )
    assert b"GGUF" in query(fixture, "--ctx", "64", settings={**guarded, **pages},
                             invalid=True)
    gguf = cases[2][0]
    fixed = query(gguf, "--ctx", "64", settings=guarded)
    request = query(gguf, "--ctx", "64", settings={**guarded, **pages})
    assert request["expert_dynamic_requested"] and "expert_dynamic_requested" not in fixed
    assert request["components"]["margin_bytes"] > fixed["components"]["margin_bytes"]
    assert request["sparse"]["used_bytes"] == fixed["sparse"]["used_bytes"]
    assert request["sparse"]["planned_layout"] == "paged-dynamic"
    assert request["sparse"]["hot_iq_ceiling_bytes"] == 0
    assert "planned_layout" not in fixed["sparse"]
    assert 0 < request["cache_index_allowance_bytes"] < request["components"]["margin_bytes"]
    hot = {"JANAS_HOT_IQ": "1"}
    assert b"JANAS_COMMIT_GUARD" in query(fixture, settings=hot, invalid=True)
    assert b"JANAS_HOT_IQ" in query(
        fixture, settings={**guarded, "JANAS_HOT_IQ": "2"}, invalid=True
    )
    for base_mode in ({}, pages):
        both = query(gguf, "--ctx", "64", settings={**guarded, **base_mode, **hot})
        assert both["hot_iq_requested"]
        assert bool(both.get("expert_dynamic_requested")) == bool(base_mode)
        assert both["components"]["margin_bytes"] > request["components"]["margin_bytes"]
        assert both["sparse"]["used_bytes"] == fixed["sparse"]["used_bytes"]
        expected = "paged-dynamic" if base_mode else "paged-fixed"
        assert both["sparse"]["planned_layout"] == expected
        assert both["sparse"]["hot_iq_ceiling_bytes"] == 0
        more = query(gguf, "--ctx", "64", "--cache-mib", "4",
                     settings={**guarded, **base_mode, **hot})
        for item in (more["sparse"], more["ordinary"]):
            raw = more["components"]["room_bytes"]
            assert item["used_bytes"] > raw
            cap = min(item["used_bytes"] - raw, item["used_bytes"] // 8)
            assert item["hot_iq_ceiling_bytes"] == cap // 4096 * 4096
    good = query(fixture, "--ctx", "64", "--kv", "8",
                 settings={**guarded, "JANAS_KV": "8"})
    assert good["kv"] == "8"
    auto = query(fixture, "--ctx", "64", settings={**guarded, "JANAS_KV": "fp16"})
    assert auto["kv"] == "fp16"
    for var, value in (("JANAS_GPU", "1"), ("JANAS_NPU", "1"),
                       ("JANAS_PLE_RAM", "1"), ("JANAS_MISS_SKIP", "0.1"),
                       ("JANAS_IQ_FAST", "1"), ("JANAS_EXPERTS", "2"),
                       ("JANAS_COMMIT_GUARD", "bad"), ("JANAS_EXPERT_CLASSES", "partial")):
        query(fixture, "--ctx", "64", settings={**guarded, var: value}, invalid=True)
    for var in ("JANAS_GPU", "JANAS_NPU"):
        assert var.encode() in query(fixture, "--ctx", "64", invalid=True,
                                     settings={k: v for k, v in guarded.items() if k != var})
    query(fixture, "--ctx", "64", "--kv", "8", invalid=True,
          settings={**guarded, "JANAS_KV": "fp16"})
    query(fixture, "--ctx", "64", "--classes", "off", invalid=True,
          settings={**guarded, "JANAS_EXPERT_CLASSES": "full"})
    assert snapshot() == before
    baseline = query(fixture.as_posix(), "--ctx", "64")
    fixture.with_suffix(".vision.jns").write_bytes(generate.generate("q1", vision=True))
    with_sidecar = query(fixture.as_posix(), "--ctx", "64")
    assert with_sidecar["components"]["scratch_bytes"] > baseline["components"]["scratch_bytes"]
    print(f"Preflight: {len(cases)} fixtures, {reports} reports, {refusals} refusals, "
          "inputs unchanged, vision block checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path, nargs="?", default=Path(__file__).resolve().parents[2]
                        / "bin" / "x86_64-windows" / "janas-memory.exe")
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled")
    with tempfile.TemporaryDirectory(prefix="janas-budget-") as tmp:
        run(parser.parse_args().exe.resolve(strict=True), Path(tmp).resolve())
