# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Hellionember
"""Build a deterministic one-layer qwen4exp JNS with an observable PLE."""
import struct
import zlib
from pathlib import Path

PAGE, DM, WIDTH, ROWS, VOCAB = 4096, 256, 128, 4104, 257
F32, Q8, IQ4_NL, BF16, Q1, PLE = 0, 8, 20, 30, 41, 222


def pack(fmt, *items):
    return struct.pack("<" + fmt, *items)


def align(value, size):
    return (value + size - 1) // size * size


def padded(blob, size):
    return blob + bytes(align(len(blob), size) - len(blob))


def fnv1a(blob):
    result = 0xCBF29CE484222325
    for byte in blob:
        result = ((result ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return result


def string(value):
    binary = value.encode("utf-8")
    return pack("Q", len(binary)) + binary


def metadata(fault, chat=False, vision=False):
    arch = "qwen4exp\x00extra" if fault == "nul" else "qwen4exp"
    entries = [
        string("general.architecture") + pack("I", 8) + string(arch),
        string("general.name") + pack("I", 8) + string("Tiny synthetic HC PLE"),
    ]
    if fault == "conflict":
        entries.append(string("general.architecture") + pack("I", 8) + string("llama"))
    integers = {
        "block_count": 1,
        "embedding_length": DM,
        "context_length": 64,
        "attention.head_count": 1,
        "attention.head_count_kv": 1,
        "attention.key_length": 256,
        "full_attention_interval": 4,
        "ssm.conv_kernel": 2,
        "ssm.state_size": 32,
        "ssm.group_count": 1,
        "ssm.time_step_rank": 8,
        "ssm.inner_size": DM,
        "hyper_connection.count": 2,
        "hyper_connection.low_rank": DM,
        "ple.ngram_size": 2,
        "ple.heads_per_ngram": 2,
        "ple.conv_kernel": 2,
        "ple.eos_token_id": 0,
        "embedding_length_per_layer_input": WIDTH,
    }
    for key, value in integers.items():
        entries.append(string("qwen4exp." + key) + pack("II", 4, value))
    for key, value in [
        ("attention.layer_norm_rms_epsilon", 1.0), ("rope.freq_base", 10000.0)
    ]:
        entries.append(string("qwen4exp." + key) + pack("If", 6, value))
    for key, values in [
        ("ple.layers", [0]),
        ("ple.layer_multipliers", [1, 2]),
        ("ple.head_offsets", [4094, 4095]),
        ("ple.head_vocab_sizes", [4, 4]),
    ]:
        kind, fmt = 4, "I"
        if key == "ple.head_offsets" and fault == "signed":
            kind, fmt, values[0] = 5, "i", -1
        if key == "ple.head_vocab_sizes" and fault == "wrapped":
            kind, fmt, values[0] = 10, "Q", (1 << 64) - 1
        entries.append(string("qwen4exp." + key) + pack("IIQ", 9, kind, len(values))
                       + pack(fmt * len(values), *values))
    if vision:
        entries.append(string("vision.bidirectional") + pack("II", 4, 1))
        entries.append(string("vision.max_soft_tokens") + pack("II", 4, 4096))
    if chat:
        entries.append(string("tokenizer.chat_template") + pack("I", 8) + string("{{ messages }}"))
    entries.append(string("tokenizer.ggml.model") + pack("I", 8) + string("gpt2"))
    # GPT-2 byte alphabet, preserving IDs 0-3 for the test prompt.
    tokens = ["<eos>", "a", "b", "c"]
    extra = 256
    for byte in range(256):
        printable = 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte <= 255
        token = chr(byte if printable else extra)
        extra += not printable
        if token not in tokens:
            tokens.append(token)
    assert len(tokens) == VOCAB
    entries.append(string("tokenizer.ggml.tokens") + pack("IIQ", 9, 8, VOCAB)
                   + b"".join(map(string, tokens)))
    entries.append(string("tokenizer.ggml.pre") + pack("I", 8) + string("qwen4"))
    entries.append(string("tokenizer.ggml.merges") + pack("IIQ", 9, 8, 0))
    entries.append(string("tokenizer.ggml.token_type") + pack("IIQ", 9, 5, VOCAB)
                   + pack("i", 3) + pack("i", 1) * (VOCAB - 1))
    entries.append(string("tokenizer.ggml.eos_token_id") + pack("II", 4, 0))
    return pack("Q", len(entries)) + b"".join(entries)


def ple_table():
    # Two interleaved LM4 buckets. A constant Walsh-domain row becomes a
    # single nonzero value in column zero. Bucket 1 flips its sign.
    signs = b"\xff" * 16 + b"\xfe" + b"\xff" * 15
    bucket_ids = bytes(row % 2 for row in range(ROWS))
    blocks = (ROWS + PAGE - 1) // PAGE
    prefix = b"".join(pack("2I", k * (PAGE // 2), k * (PAGE // 2)) for k in range(blocks))
    row_bytes = WIDTH // 2 + 2
    overrides = {4095: (8, 0x3800), 4096: (9, 0x3800), 4097: (15, 0x3400)}
    buckets = [bytearray(), bytearray()]
    for row in range(ROWS):
        code, scale = overrides.get(row, (7, 0))
        buckets[row % 2] += bytes([code * 17]) * (WIDTH // 2) + pack("H", scale)
    signs_at = 480
    ids_at = signs_at + len(signs)
    prefix_at = ids_at + len(bucket_ids)
    data_at = prefix_at + len(prefix)
    total = data_at + sum(map(len, buckets))
    header = (pack("6I", 0x31514D4C, ROWS, WIDTH, 2, PAGE, blocks)
              + pack("32B", 4, 4, *([0] * 30))
              + pack("32I", row_bytes, row_bytes, *([0] * 30))
              + pack("32Q", 0, len(buckets[0]), *([0] * 30))
              + pack("5Q", signs_at, ids_at, prefix_at, data_at, total))
    assert len(header) == signs_at
    return header + signs + bucket_ids + prefix + b"".join(buckets)


def iq4nl_table():
    # One nonzero 32-value block in each selected row. The first nibble
    # selects -22, +69 or -127; every other nibble in that block selects +1.
    row_bytes = WIDTH // 32 * 18
    table = bytearray(ROWS * row_bytes)
    for row, code, scale in [(4095, 6, 0x2800), (4096, 13, 0x2800), (4097, 0, 0x2c00)]:
        at = row * row_bytes
        block = pack("HB", scale, 0x80 | code) + bytes([0x88]) * 15
        table[at:at + len(block)] = block
    return table


def q1_table():
    table = bytearray(18 * ROWS)
    for row, scale, bits in [(4095, 0.5, 0xaa), (4096, 2.0, 0x55), (4097, 4.0, 0xaa)]:
        table[row * 18:(row + 1) * 18] = pack("e", scale) + bytes([bits]) * 16
    return table


def generate(format_name, fault=None, shared=False, chat=False, vision=False):
    data = bytearray()
    tensors = []
    meta = metadata(fault, chat=chat, vision=vision)
    resident_at = 6 * PAGE + align(len(meta), PAGE)

    def add(name, typ, cols, rows=0, payload=None):
        if payload is None:
            count = cols * (rows or 1)
            if typ == F32:
                payload = pack("f", 0.0 if "conv1d" in name else 1.0) * count
            elif typ == BF16:
                payload = bytes(count * 2)
            else:
                assert typ == Q8 and cols % 32 == 0
                payload = bytes(count // 32 * 34)
        alignment = PAGE if typ in [PLE, IQ4_NL, Q1] else 64
        if shared:
            alignment = PAGE if name == "blk.0.ple_norm_conv.weight" else 64
        data.extend(bytes(align(len(data), alignment) - len(data)))
        tensors.append(pack("64sII7Q", name.encode("utf-8"), typ, 2 if rows else 1,
                            cols, rows, 0, 0, resident_at + len(data), len(payload), 0))
        data.extend(payload)

    def selector(rows):
        # Q8_0 row 0 is e_0; all other rows are zero.
        return pack("HB", 0x3c00, 1) + bytes(rows * DM // 32 * 34 - 3)

    add("token_embd.weight", Q8, DM, VOCAB)
    add("output.weight", Q8, DM, VOCAB, selector(VOCAB))
    for part in ["output_hc", "blk.0.hc_attn", "blk.0.hc_ffn"]:
        add(part + "_norm.weight", F32, 2 * DM)
        add(part + "_down.weight", BF16, 2 * DM, DM)
        add(part + "_up.weight", BF16, DM, 2 * DM)
        if part != "output_hc":
            add(part + "_inject.weight", BF16, 2 * DM, 2)

    for name, cols, rows in [
        ("attn_qkv", DM, 320), ("attn_gate", DM, DM), ("ssm_out", DM, DM),
        ("ffn_gate_shexp", DM, DM), ("ffn_up_shexp", DM, DM), ("ffn_down_shexp", DM, DM),
        ("ple_key", DM, 2 * DM),
    ]:
        add("blk.0." + name + ".weight", Q8, cols, rows)
    add("blk.0.ple_value.weight", Q8, DM, DM, selector(DM))
    for name, cols, rows in [
        ("ssm_alpha.weight", DM, 8), ("ssm_beta.weight", DM, 8),
        ("ssm_conv1d.weight", 2, 320), ("ssm_dt.bias", 8, 0),
        ("ssm_a", 8, 0), ("ssm_norm.weight", 32, 0), ("ffn_gate_inp_shexp.weight", DM, 0),
        ("ple_norm_key.weight", 2 * DM, 0), ("ple_norm_query.weight", 2 * DM, 0),
        ("ple_norm_conv.weight", 2 * DM, 0), ("ple_conv1d.weight", 2, 2 * DM),
    ]:
        if not (shared and name == "ple_norm_conv.weight"):
            add("blk.0." + name, F32, cols, rows)
    if shared:
        # Put 512 nonzero floats on the same page as the start of PLE.
        add("blk.0.ple_norm_conv.weight", F32, 2 * DM)
    ple_type, make_table = {
        "lamq": (PLE, ple_table),
        "iq4nl": (IQ4_NL, iq4nl_table),
        "q1": (Q1, q1_table),
    }[format_name]
    add("per_layer_token_embd.weight", ple_type, WIDTH, ROWS, make_table())

    # One expert with three zero Q8_0 projections. JNS uses 256-byte
    # matrix alignment, with the whole slot padded to a page.
    matrix_bytes = DM * DM // 32 * 34
    step = align(matrix_bytes, 256)
    expert = bytes(align(2 * step + matrix_bytes, PAGE))
    layer = pack("4Q", *([len(expert)] * 4))
    for part in range(3):
        layer += pack("4I2Q", Q8, DM, DM, 0, step * part, matrix_bytes)
    layer += bytes(64)

    data = padded(data, PAGE)
    experts_at = resident_at + len(data)
    offsets = pack("Q", experts_at)
    sums = pack("Q", zlib.crc32(expert))
    directory = b"".join(tensors)
    assert PAGE < len(directory) <= 2 * PAGE
    header = pack(
        "8sIIQ32s4I15Q", b"JANASLLM", 3, PAGE, experts_at + len(expert), b"qwen4exp",
        1, 1, 1, DM, PAGE, 2 * PAGE, 3 * PAGE, 4 * PAGE, len(tensors),
        6 * PAGE, len(meta), resident_at, len(data), experts_at, len(expert),
        fnv1a(layer + offsets + sums + directory), zlib.crc32(meta), 0, 0,
    )
    header = header[:-8] + pack("Q", fnv1a(header))
    return b"".join(padded(x, PAGE) for x in (header, layer, offsets, sums, directory, meta, data, expert))


def split(prefix, mode, fault=None):
    jns = generate(mode, fault)
    header = struct.unpack_from("<8sIIQ32s4I15Q", jns)
    directory, count, off, size = header[12:16]
    meta = jns[off:off + size]
    entries, = struct.unpack_from("<Q", meta)
    groups = [[], []]
    for i in range(count):
        name, typ, nd, c, r, _, _, at, length, _ = struct.unpack_from(
            "<64sII7Q", jns, directory + i * 128
        )
        name = name.rstrip(b"\0").decode("ascii")
        part = int(name == "per_layer_token_embd.weight")
        groups[part].append((name, typ, (c, r)[:nd], jns[at:at + length]))
    for op in ("gate", "up", "down"):
        groups[0].append(("blk.0.ffn_" + op + ".weight", Q8,
                          (DM, DM), bytes(DM * DM // 32 * 34)))
    for part, tensors in enumerate(groups):
        info = (string("split.no") + pack("IH", 2, part)
                + string("split.count") + pack("IH", 2, 2)
                + string("split.tensors.count") + pack("Ii", 5, count + 3))
        head = pack("4sIQQ", b"GGUF", 3, len(tensors), (0 if part else entries) + 3)
        head += (b"" if part else meta[8:]) + info
        data = bytearray()
        for name, typ, dims, raw in tensors:
            head += string(name) + pack("I", len(dims)) + pack("Q" * len(dims), *dims)
            head += pack("IQ", typ, len(data))
            data.extend(padded(raw, 32))
        path = Path(str(prefix) + f"-{part+1:05d}-of-00002.gguf")
        with path.open("xb") as f:
            f.write(padded(head, 32))
            f.write(data)
    return Path(str(prefix) + "-00001-of-00002.gguf")
