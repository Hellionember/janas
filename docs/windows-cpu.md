# Windows CPU memory and GGUF reading

This fork adds an estimate-only command and three independent, opt-in switches. They can be used separately from [the automatic disk PLE reservation](windows-ple.md). The preflight and admission guard target single-sequence Qwen4-HC text inference on Windows x86-64. The GGUF read switch applies to Windows expert handles.

## Check memory without starting inference

After a CPU release build, use a dedicated PowerShell window. Substitute the first part of a local GGUF or a JNS file.

```powershell
$probe = '.\bin\x86_64-windows\janas-memory.exe'
$model = 'D:/models/example-00001-of-00002.gguf'
& $probe $model --ctx 50000 --classes full --cache-mib 9216
& $probe $model --ctx 16384 --cache-mib auto --json
```

The tool opens the model directory and metadata, including a matching vision companion when it sets a minimum prefill block. GGUF header reads may extend beyond the metadata. It allocates neither the resident model nor the expert cache and performs no inference. Use the same path spelling for the check and the eventual open. Forward slashes also work on Windows.

* `--ctx` uses tokens, default 16,384. A request above the supported context is declined. The tool does not silently shorten the request.
* `--cache-mib` and `--reserve-mib` use integer MiB. Zero selects automatic sizing. The default reserve is the larger of 2 GiB and one fifth of physical memory. The separate `janas-chat` options `--cache` and `--reserve` take **GiB**.
* `--kv` accepts `8`, `16`, `k8v4`, `fp16` or `bf16`. The guard keeps the requested KV mode. Automatic KV for this CPU profile is 8. Conflicting explicit KV and `JANAS_KV` settings cause an error.
* `--classes full` models exact-size placement when the full cache fits. `--classes off` models the original layout. To use the chosen layout at load time, set `JANAS_EXPERT_CLASSES` accordingly.
* Exit 0 means the selected case fits the current **estimate**. Exit 3 means defer. Exit 2 means invalid input, missing counters or an unsupported configuration. Check the exit status before parsing JSON.

Without the guard the utility evaluates the specified CPU scenario even in a shell configured for another device. With `JANAS_COMMIT_GUARD=1`, set both `JANAS_GPU=0` and `JANAS_NPU=0` for preflight. CPU, KV and cache configuration conflicts then cause an error before the file is opened. Additional probes such as LangFix or Ana-Net are checked when examining the model metadata. Set the same options for the actual load. A matching estimate still cannot validate model contents, API-only options, or future free memory.

### Reading a result

`selected` is `sparse` when the PLE layout qualifies and sparse allocation is enabled, otherwise `ordinary`. Compare both reports. If the reservation fails, the guard checks the ordinary path again. The estimate charges a conventional allocation conservatively to both RAM and commit, including pages that might never enter the working set.

| JSON field | Meaning |
| --- | --- |
| `physical_available_bytes` | RAM currently available to Windows. |
| `commit_available_bytes` | Lower of process commit headroom and the current system limit minus committed pages, converted to bytes. |
| `fixed_bytes` | Resident allocation, KV and sparse attention, recurrent state, workspace and an allowance for runtime costs. |
| `cache_bytes` / `used_bytes` | Requested or selected cache budget / bytes for whole slots. |
| `slots` / `components.total_slots` | Number of slots that can fit / number of routed experts across layers. |
| `required_bytes` | Fixed cost plus the actual arena with guard page, rounding and alignment. |
| `reserve_bytes` | Additional headroom to leave available for other programs. |
| `ram_short_bytes` / `commit_short_bytes` | Independent deficits after including the reserve. |

The admission test requires `required_bytes + reserve_bytes` to fit **both** counters. A runtime allowance includes 256 MiB for metadata, workers and transient costs, plus estimates for the vocabulary, cache bookkeeping and certain model conversions. It is an engineering estimate for a single text sequence. Other jobs, a changing page file, fragmentation, extra sequences and future allocations can still cause failures. The calculation does not assume future page file growth. See Microsoft's [MEMORYSTATUSEX](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex) and [PERFORMANCE_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-performance_information).

## Optional checks when opening a model

Use a dedicated shell. These settings apply to the current shell and its future children. They start no program. Keep them in effect when checking the final configuration with `janas-memory`.

```powershell
$env:JANAS_GPU = '0'
$env:JANAS_NPU = '0'
$env:JANAS_PLE_RAM = '0'
$env:JANAS_IQ_FAST = '0'
$env:JANAS_MISS_SKIP = '0'
$env:JANAS_COMMIT_GUARD = '1'
```

`JANAS_COMMIT_GUARD=1` protects the public `janas_llm_open` path used by chat and server. An explicit CPU-only configuration is required. Disable MTP and draft models. For a first manual text run use `--no-mtp --no-tune --no-preload --kv 8`. The guard has no scheduling function. Setting it to `0` or leaving it unset keeps the ordinary API policy. Internal test programs calling the low-level model constructor directly do not inherit API admission.

1. Before resident allocation, check available RAM and commit against the selected context and working buffers. Keep an explicit cache budget or refuse it. Bound an automatic cache by the smaller headroom. The automatic floor is 1 GiB or all slots when smaller, subject to serving at least one requested set of experts.
2. On failure of a sparse reservation, sample again before trying the conventional allocation. The latter can cost several more GiB.
3. Before allocating the expert arena, verify there is still room for that arena and the requested reserve. If another program has consumed the margin, stop the open.

The guard supports the CPU disk PLE profile with fixed-size, non-planar expert slots within each layer. It declines unsupported metadata, MTP, drafting, IQ growth, expert count overrides, miss skipping and unbudgeted optional probes such as LangFix or Ana-Net. Use the same settings for the preflight and guarded open. The estimates cover text operation. They do not include running a vision encoder or serving concurrent conversations. They do not replace an OS memory limit.

## Optional layout and I/O

**`JANAS_EXPERT_CLASSES=full`** uses exact slot sizes for compatible Qwen4-HC GGUF files on Windows x86-64 CPU. The opt-in changes cache layout after precision and quality choices. GPU, NPU, MTP, LAMQ, bit planes, IQ growth, single-size files and partial budgets keep the original layout. Fully grouped placement requires all keys to fit. This mode does not repartition a partially filled cache.

For example, 6,144 slots of 836 KiB, 2,048 of 932 KiB and 2,048 of 1,060 KiB consume 9,437,184,000 bytes. Giving every slot 1,060 KiB uses 11,114,905,600 bytes. With a 9 GiB budget the two layouts fit 10,240 and 8,903 slots respectively. This is capacity, separate from the number of experts requested in a single batch or the number actually read. Prefetch, warm-up and eviction can still affect misses.

**`JANAS_GGUF_OVERLAPPED=1`** tries to reopen each Windows GGUF expert handle with `FILE_FLAG_OVERLAPPED` while keeping the Windows file cache. A failed reopen or conversion to a CRT descriptor retains the original descriptor. JNS handles are unchanged. See [ReOpenFile](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-reopenfile).

Short, cached single requests can get slower. Larger batches through a worker pool can benefit. The direct GGUF layout describes which bytes are read. It does not by itself imply unbuffered device access. Test the switch separately from slot placement. Unset the variable or set it to `0` to return to the original path.

## Reproduce the checks

Use the [Windows CPU build and PLE instructions](windows-ple.md#reproduce-without-a-model-download) first. Then, from the source root in the same MinGW-w64 shell with Python 3.10+ and GCC:

```sh
(
    test_dir="$(mktemp -d)" || exit 1
    export TMPDIR="$(cygpath -m "$test_dir")"
    for t in test_win_budget test_gguf_overlapped test_gguf_classes; do
        "bin/x86_64-windows/$t.exe" || exit 1
    done
    python -B tests/ple/budget.py || exit 1
    python -B tests/ple/guard.py || exit 1
    python -B tests/ple/combined.py || exit 1
    rmdir "$test_dir"
)
```

The budget test uses synthetic snapshots at the exact limit and one byte below it. The CLI test creates JNS, split GGUF and vision companion fixtures and verifies that the input files stay unchanged. The guard test links with GNU `--wrap` hooks to exercise the real API with simulated pressure and failed reservations. Its inputs are tiny generated models.

The combined test generates a three-layer GGUF with three expert sizes and a second file with zeroed experts. For each Windows I/O path it exercises all eight switch combinations at the same cache budget, then checks the one-byte boundary and automatic sizing. It compares all expert matrix bytes, six positions of logits and two greedy tokens against a reference with ordinary PLE allocation. Windows mapping and file modes are checked directly. The allocation guard samples real counters, so run on a machine with headroom for a small test process. None of these tests measures full-model generation speed.
