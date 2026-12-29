# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Check page-backed expert slots and hot IQ2 on a tiny Windows GGUF."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from combined import JNS_TENSOR, parameter
from generate import DM, F32, IQ4_NL, PAGE, Q8, generate, pack, padded, string
from run import compile_check

IQ2_XXS = 16
EXPERTS, LAYERS, CONTEXT = 12, 3, 192


def iq2_matrix(expert, part, active):
    # A single nonzero row. Grid 0 and sign mask 0 select positive 8s.
    # Each projection and expert has its own exactly representable scale.
    # The signal must survive Q8 quantization of the final activation.
    scale = ((expert + 4) * (part + 1)) / 4 if active else 0
    return pack("e", scale) + bytes(66 * DM - 2)


def fixture(path, active, top_k=1):
    source = generate("iq4nl", chat=True)
    header = struct.unpack_from("<8sIIQ32s4I15Q", source)
    directory, count, off, size = header[12:16]
    entries, = struct.unpack_from("<Q", source, off)
    meta = source[off + 8:off + size]
    for key, old, new in (("block_count", 1, LAYERS),
                          ("context_length", 64, CONTEXT)):
        meta = meta.replace(parameter(key, old), parameter(key, new), 1)
    meta += parameter("expert_count", EXPERTS) + parameter("expert_used_count", top_k)
    meta += string("general.alignment") + pack("II", 4, PAGE)

    row = DM // 32 * 34
    tensors = []
    for i in range(count):
        raw_name, kind, nd, c, r, _, _, at, length, _ = JNS_TENSOR.unpack_from(
            source, directory + i * JNS_TENSOR.size
        )
        name = raw_name.rstrip(b"\0").decode("ascii")
        payload = source[at:at + length]
        if name == "token_embd.weight":
            embedding = bytearray(payload)
            for expert in range(EXPERTS):
                index = (expert + 1) * row
                embedding[index:index + 2] = pack("e", 1.0)
                embedding[index + 2 + expert + 4] = 1
            payload = bytes(embedding)
        elif name == "output.weight":
            # Move the nonzero row from EOS to token 1.
            payload = bytes(row) + payload[:row] + payload[2 * row:]
        elif name == "blk.0.ple_value.weight":
            payload = bytes(length)
        names = [name]
        if name.startswith("blk.0.") and ".ple_" not in name:
            names.extend(name.replace("blk.0.", f"blk.{layer}.")
                         for layer in range(1, LAYERS))
        tensors.extend((key, kind, (c, r)[:nd], payload) for key in names)

    # Token t favours t-1..t+top_k-2. Distinct scores avoid ties in the
    # eight-way test, including the switch from 0..7 to 4..11.
    def score(i, expert):
        distance = (expert - i + 4) % EXPERTS
        return float(top_k - distance) / top_k if 4 <= i < 4 + EXPERTS and distance < top_k else 0.0

    router = b"".join(pack("f", score(i, expert))
                      for expert in range(EXPERTS) for i in range(DM))
    types = ((IQ2_XXS,) * 3, (Q8, Q8, IQ4_NL), (Q8,) * 3)
    for layer, kinds in enumerate(types):
        tensors.append((f"blk.{layer}.ffn_gate_inp.weight", F32, (DM, EXPERTS), router))
        for part, (operation, kind) in enumerate(zip(("gate", "up", "down"), kinds)):
            if kind == IQ2_XXS:
                payload = b"".join(iq2_matrix(e, part, active) for e in range(EXPERTS))
            else:
                block = 34 if kind == Q8 else 18
                payload = bytes(block * DM * DM // 32 * EXPERTS)
            tensors.append((f"blk.{layer}.ffn_{operation}_exps.weight",
                            kind, (DM, DM, EXPERTS), payload))

    # Keep sparse PLE after the other resident tensors.
    tensors.sort(key=lambda t: t[0] == "per_layer_token_embd.weight")
    head = pack("4sIQQ", b"GGUF", 3, len(tensors), entries + 3) + meta
    offset = 0
    for name, kind, dims, raw in tensors:
        head += string(name) + pack("I", len(dims)) + pack("Q" * len(dims), *dims)
        head += pack("IQ", kind, offset)
        offset += (len(raw) + PAGE - 1) // PAGE * PAGE
    with path.open("xb") as file:
        file.write(padded(head, PAGE))
        for _, _, _, raw in tensors:
            file.write(padded(raw, PAGE))


def main():
    with tempfile.TemporaryDirectory(prefix="janas-dynamic-") as work:
        scratch = Path(work).resolve()
        check = compile_check(scratch, "dynamic.c", (
            "-Wl,--wrap=janas_budget_memory",
            "-Wl,--wrap=janas_expert_cache_create_pages",
            "-Wl,--wrap=janas_iq_view_pack",
        ))
        active, zero = scratch / "iq2.gguf", scratch / "zero-experts.gguf"
        fixture(active, active=True)
        fixture(zero, active=False)
        packet = scratch / "top-eight.gguf"
        fixture(packet, active=True, top_k=8)
        env = {key: value for key, value in os.environ.items()
               if not key.upper().startswith("JANAS_")}
        env.update(JANAS_GPU="0", JANAS_NPU="0", JANAS_PLE_RAM="0",
                   JANAS_WARM="0", JANAS_PREFETCH="0", JANAS_PREFETCH_PREFILL="0",
                   JANAS_TUNE="0", JANAS_BLOCK_THREADS="1", JANAS_URING_BATCH="16",
                   JANAS_IQ_FAST="0", JANAS_MISS_SKIP="0", JANAS_COMMIT_GUARD="1",
                   JANAS_EXPERT_CLASSES="off", JANAS_CACHE_DIR=str(scratch),
                   HOME=str(scratch))
        for overlap in ("0", "1"):
            print(f"Buffered overlapped reads: {overlap}", flush=True)
            subprocess.run([check, active, zero, packet], cwd=scratch,
                           env=dict(env, JANAS_URING=overlap,
                                    JANAS_GGUF_OVERLAPPED=overlap),
                           timeout=120, check=True)
        print("Forced AVX2 fallback", flush=True)
        subprocess.run([check, active, zero, packet], cwd=scratch,
                       env=dict(env, JANAS_URING="0", JANAS_GGUF_OVERLAPPED="0",
                                JANAS_KERNELS="avx2"),
                       timeout=120, check=True)


if __name__ == "__main__":
    main()
