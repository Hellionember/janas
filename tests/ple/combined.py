# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Exercise Windows admission and expert reads on two synthetic qwen4exp GGUFs."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from generate import DM, F32, IQ4_NL, PAGE, Q8, generate, pack, padded, string
from run import compile_check

EXPERTS, LAYERS = 4, 3
JNS_TENSOR = struct.Struct("<64sII7Q")


def parameter(name, value):
    return string("qwen4exp." + name) + pack("II", 4, value)


def matrix(kind, expert, layer, enabled):
    # First row/first block only. IQ4_NL code 8 has value 1, same as Q8_0.
    # This holds quantized values constant while changing the packed format.
    block_size = {Q8: 34, IQ4_NL: 18}[kind]
    if not enabled:
        return bytes(block_size * DM * DM // 32)
    scale = (expert + 1) * (layer + 1) / 8
    block = pack("e", scale)
    block += bytes([1 if kind == Q8 else 0x88]) * (block_size - 2)
    return block + bytes(block_size * (DM * DM // 32 - 1))


def fixture(path, enabled):
    source = generate("iq4nl", chat=True)
    header = struct.unpack_from("<8sIIQ32s4I15Q", source)
    directory, count, off, size = header[12:16]
    entries, = struct.unpack_from("<Q", source, off)
    meta = source[off + 8:off + size].replace(
        parameter("block_count", 1), parameter("block_count", LAYERS), 1
    )
    meta += parameter("expert_count", EXPERTS) + parameter("expert_used_count", 1)
    meta += string("general.alignment") + pack("II", 4, PAGE)

    q8_row_bytes = DM // 32 * 34
    tensors = []
    for i in range(count):
        name, kind, nd, c, r, _, _, at, length, _ = JNS_TENSOR.unpack_from(
            source, directory + i * JNS_TENSOR.size
        )
        name = name.rstrip(b"\0").decode("ascii")
        payload = source[at:at + length]
        if name == "token_embd.weight":
            embedding = bytearray(payload)
            for e in range(EXPERTS):
                index = (e + 1) * q8_row_bytes
                embedding[index:index + 2] = pack("e", 1.0)
                embedding[index + 2 + e + 4] = 1
            payload = bytes(embedding)
        if name == "output.weight":
            # The nonzero head row is token 1, so decode does not stop at EOS.
            payload = bytes(q8_row_bytes) + payload[:q8_row_bytes] + payload[2 * q8_row_bytes:]
        if name == "blk.0.ple_value.weight":
            payload = bytes(length)
        names = [name]
        if name.startswith("blk.0.") and ".ple_" not in name:
            names += [name.replace("blk.0.", f"blk.{layer}.") for layer in range(1, LAYERS)]
        tensors.extend((key, kind, (c, r)[:nd], payload) for key in names)

    router = b"".join(
        pack("f", float(i == (e + 4))) for e in range(EXPERTS) for i in range(DM)
    )
    for layer, kinds in enumerate(((IQ4_NL,) * 3, (Q8, Q8, IQ4_NL), (Q8,) * 3)):
        tensors.append((f"blk.{layer}.ffn_gate_inp.weight", F32, (DM, EXPERTS), router))
        for operation, kind in zip(("gate", "up", "down"), kinds):
            payload = b"".join(matrix(kind, e, layer, enabled) for e in range(EXPERTS))
            tensors.append((f"blk.{layer}.ffn_{operation}_exps.weight",
                            kind, (DM, DM, EXPERTS), payload))

    # The GGUF loader lays out the non-expert tensors in directory order.
    # Place the disk table after the router weights to exercise sparse PLE.
    tensors.sort(key=lambda t: t[0] == "per_layer_token_embd.weight")
    head = pack("4sIQQ", b"GGUF", 3, len(tensors), entries + 3) + meta
    data = bytearray()
    for name, kind, dims, raw in tensors:
        head += string(name) + pack("I", len(dims)) + pack("Q" * len(dims), *dims)
        head += pack("IQ", kind, len(data))
        data.extend(padded(raw, PAGE))
    path.write_bytes(padded(head, PAGE) + data)


def main():
    with tempfile.TemporaryDirectory(prefix="janas-combined-") as work:
        scratch = Path(work).resolve()
        check = compile_check(scratch, "combined.c", ("-Wl,--wrap=janas_budget_memory",))
        active, zero = scratch / "routed.gguf", scratch / "zero-experts.gguf"
        fixture(active, enabled=True)
        fixture(zero, enabled=False)
        env = {key: value for key, value in os.environ.items()
               if not key.upper().startswith("JANAS_")}
        env.update(JANAS_GPU="0", JANAS_NPU="0", JANAS_PLE_RAM="0",
                   JANAS_WARM="0", JANAS_PREFETCH="0", JANAS_PREFETCH_PREFILL="0",
                   JANAS_TUNE="0", JANAS_BLOCK_THREADS="1", JANAS_URING_BATCH="16",
                   JANAS_IQ_FAST="0", JANAS_MISS_SKIP="0",
                   JANAS_CACHE_DIR=str(scratch), HOME=str(scratch))
        # Isolate I/O-mode state. Within each process every case compares to
        # the same unguarded reference, including all eight combinations.
        for ring in ("0", "1"):
            print(f"JANAS_URING={ring}", flush=True)
            subprocess.run([check, active, zero], cwd=scratch,
                           env=dict(env, JANAS_URING=ring), timeout=120, check=True)


if __name__ == "__main__":
    main()
