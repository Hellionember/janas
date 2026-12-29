# Windows CPU experiments in this fork

This is an independent fork of [Janas](https://github.com/prabanta-dev/janas) based on [3c57dc6](https://github.com/prabanta-dev/janas/commit/3c57dc6deab8d269b1b7451983a34f2bdbc0a449). Build from source to exercise these changes. The upstream release binaries linked from the main README have their own version history. No weights are distributed here.

For the separate estimate-only tool, optional load guard and expert I/O settings see [Windows CPU memory and GGUF reading](windows-cpu.md).

## Disk-backed n-gram embeddings

Qwen4-HC uses a large table called `per_layer_token_embd.weight`. When that table stays in the file, the loader needs its address range but reads individual rows from disk. The previous Windows allocation still requested private commit for the entire resident region. A small working set can coexist with a large commit charge.

The Windows x86-64 CPU loader can reserve the full address range and commit only the prefix and any last partial page. It keeps the original virtual offsets and 2 MiB alignment. It releases the original reservation on close and on failed loads. See [VirtualAlloc](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualalloc) and [the implementation](../src/llm/ple_win.c).

Use these settings in a **dedicated shell** before opening an eligible model. They affect the shell's children only.

```powershell
$env:JANAS_GPU = '0'
$env:JANAS_NPU = '0'
$env:JANAS_PLE_RAM = '0'
```

| `JANAS_PLE_SPARSE` | Effect |
| --- | --- |
| Unset | Apply the optimization automatically when all checks pass. |
| `1` | Same checks. On success, print the number of bytes reserved without commit to stderr. |
| `0` | Always use the original allocation for comparison. |

The NPU can also be disabled via `no_npu` in the internal model options. Requesting GPU execution, loading the table into RAM, an unknown layout, an incompatible OS page size, or failure of the reservation selects the original allocation. A fallback can require much more commit. The switch does not set an overall memory limit.

Eligible tables end the resident region, start on a 4 KiB boundary and do not share their pages with other resident tensors. The amount skipped is `floor(table_bytes / 4096) × 4096`. The private memory delta between processes can differ because the ordinary allocator rounds and overallocates for alignment. Working set, system commit and SSD writes are separate measurements.

| Table encoding | Input | Scope |
| --- | --- | --- |
| LAMQ PLE (222) | JNS | Disk reads use the existing LAMQ implementation. |
| IQ4_NL (20) | JNS or GGUF | Existing row decoder, with eligible disk pages reserved on Windows. |
| Q1_0 (41) | JNS or GGUF, including a split table | Only the `qwen4exp` n-gram table, exactly 128 values in 18 bytes per row. |

For Q1_0 the first two bytes store a little-endian FP16 scale. The next 16 bytes encode the signs, low bit first. The reader validates the name, rank, shape, length and architecture, including declarations in other GGUF parts. It rejects Q1_0 in other tensors. It never rewrites the input or creates a second model file. This change covers the embedding table only. Other tensors, devices and full model quality require separate validation.

## Other Windows and file I/O changes

* A JNS table that starts partway through a page can share the page with another tensor. Read the shared page even when PLE stays on disk. The regression fixture checks all 512 preceding floats directly. See [upstream report 110](https://github.com/prabanta-dev/janas/issues/110).
* The two Vulkan self-check tests compile and report a skip when Vulkan support is absent. See [upstream report 109](https://github.com/prabanta-dev/janas/issues/109).
* A direct GGUF plan whose final rounded read would cross a part's EOF falls back to the existing buffered assembly for that expert. Earlier complete reads stay eligible. See [upstream report 108](https://github.com/prabanta-dev/janas/issues/108).
* Each Windows read queue creates one event up front. It grows to its actual high-water mark and reuses the events. If growth fails, the caller can drain and retry with existing events. With all three 256-entry queues active, the initial count falls from 768 events to 3. Peak count can still reach 768. Queue routing thresholds are unchanged.

## Reproduce without a model download

Use a Windows x64 MSYS2 UCRT64 or MINGW64 shell with GCC and native Python 3.10 or later on PATH. The test runner uses the Python standard library. The following commands build the release, then run only local tests.

```sh
./build.sh release build || exit 1
(
test_dir="$(mktemp -d)" || exit 1
export TMPDIR="$(cygpath -m "$test_dir")"
for t in test_ple_win test_ple_q1 test_uring_win test_gguf test_jns test_jns_gguf \
         test_expert_cache test_expert_cache_classes test_lamq \
         test_gpu_selfcheck_cache test_gpu_selfcheck_wrong; do
    "bin/x86_64-windows/$t.exe" || exit 1
done
python -B tests/ple/run.py || exit 1
python -B tests/ple/run.py --large || exit 1
rmdir "$test_dir"
)
```

The optional runner compiles [a small checker](../tests/ple/check.c) against the release archives. To supply an existing checker, pass its path as the first argument. It creates private temporary fixtures and removes them on exit. `--large` uses 262,144 rows in a one-layer synthetic model. It does not open any installed model.

Each valid fixture uses a two-token prefill and one continuation. The checker verifies the selected embeddings and scores against expected values. It compares all 771 scores byte for byte within each format across disk, disabled reservation and RAM modes, including split GGUF where applicable. It replays the prompt one token at a time and restores a saved n-gram state after using another history. The negative cases check signed and overflowing head ranges, conflicting architectures and an embedded NUL. On Windows it checks the mapped pages, alignment and release and prints changes in process private usage and working set.

The integration checks are separate from `./build.sh release test`. Small fixtures and sampled real rows do not establish end-to-end throughput, accuracy, GPU support or peak memory on a full-size model.
