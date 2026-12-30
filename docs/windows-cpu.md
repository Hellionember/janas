# Windows CPU memory and GGUF reading

This fork adds a metadata-only memory check, a guard for model opening and optional changes to GGUF reading and expert caching. The preflight and guard target single-sequence Qwen4-HC text inference on Windows x86-64. The options below are independent of [automatic disk PLE reservation](windows-ple.md).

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
* `--classes full` models exact-size placement when the full cache fits. `--classes off` disables that special layout. Set `JANAS_EXPERT_CLASSES` accordingly when opening a model.
* Exit 0 means the selected case fits the current **estimate**. Exit 3 means defer. Exit 2 means invalid input, missing counters or an unsupported configuration. Check the exit status before parsing JSON.

Without the guard the utility evaluates the specified CPU scenario even in a shell configured for another device. With `JANAS_COMMIT_GUARD=1`, set both `JANAS_GPU=0` and `JANAS_NPU=0` for preflight. CPU, KV and cache configuration conflicts then cause an error before the file is opened. Additional probes such as LangFix or Ana-Net are checked when examining the model metadata. Set the same options for the actual load. A matching estimate still cannot validate model contents, API-only options, or future free memory.

### Reading a result

`selected` is `sparse` when the PLE layout qualifies and sparse allocation is enabled, otherwise `ordinary`. Compare both reports. If the reservation fails, the guard checks the ordinary path again. The estimate charges a conventional allocation conservatively to both RAM and commit, including pages that might never enter the working set.

| JSON field | Meaning |
| --- | --- |
| `physical_available_bytes` | RAM currently available to Windows. |
| `commit_available_bytes` | Lower of process commit headroom and the current system limit minus committed pages, converted to bytes. |
| `fixed_bytes` | Resident allocation, KV and sparse attention, recurrent state, workspace and an allowance for runtime costs. |
| `cache_bytes` / `used_bytes` | Requested or selected budget / bytes for whole slots or the effective page limit. |
| `slots` / `components.total_slots` | Number of slots that can fit / number of routed experts across layers. |
| `required_bytes` | Fixed cost plus a conservative arena charge with guard page, rounding and alignment. |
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
3. Before allocating the expert arena, verify there is still room for that arena and the requested reserve. With a page option enabled, include the estimated cache indices that have yet to be allocated. If another program has consumed the margin, stop the open.

The guard supports the CPU disk PLE profile with fixed-size, non-planar expert slots within each layer. At open it declines unsupported metadata, MTP, drafting, IQ growth, expert count overrides, miss skipping and unbudgeted optional probes such as LangFix or Ana-Net. After opening, a manual `/experts` command or `janas_llm_set_experts` can still change routing. Leave the model's expert count unchanged for accuracy and performance comparisons. Use the same settings for the preflight and guarded open. The estimates cover text operation. They do not include running a vision encoder or serving concurrent conversations. They do not replace an OS memory limit.

## Optional layout and I/O

**`JANAS_EXPERT_CLASSES=full`** uses exact slot sizes for compatible Qwen4-HC GGUF files on Windows x86-64 CPU. The opt-in changes cache layout after precision and quality choices. GPU, NPU, MTP, LAMQ, bit planes, IQ growth, single-size files and partial budgets do not use this grouped layout. Fully grouped placement requires all keys to fit. This mode does not repartition a partially filled cache.

For example, 6,144 slots of 836 KiB, 2,048 of 932 KiB and 2,048 of 1,060 KiB consume 9,437,184,000 bytes. Giving every slot 1,060 KiB uses 11,114,905,600 bytes. With a 9 GiB budget the two layouts fit 10,240 and 8,903 slots respectively. This is capacity, separate from the number of experts requested in a single batch or the number actually read. Prefetch, warm-up and eviction can still affect misses.

**`JANAS_GGUF_OVERLAPPED=1`** tries to reopen each Windows GGUF expert handle with `FILE_FLAG_OVERLAPPED` while keeping the Windows file cache. A failed reopen or conversion to a CRT descriptor retains the original descriptor. JNS handles are unchanged. See [ReOpenFile](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-reopenfile).

Short, cached single requests can get slower. Larger batches through a worker pool can benefit. The direct GGUF layout describes which bytes are read. It does not by itself imply unbuffered device access. Test the switch separately from slot placement. Unset the variable or set it to `0` to return to the original path.

## Single-token Q5_K output on AVX-VNNI

`JANAS_Q5K_HEAD_PREFETCH=1` is an opt-in CPU experiment for Qwen4-HC. It moves the three prefetch hints per Q5_K block from 2048/2112/2176 to 4096/4160/4224 bytes ahead and omits the hints in the last three rows of the matrix. It uses the existing thread pool and dot product. The weight file, arithmetic, full output vocabulary and sampler are unchanged.

Set `$env:JANAS_Q5K_HEAD_PREFETCH = '1'` in the PowerShell session that will start a **newly built** Janas process. Use `Remove-Item Env:JANAS_Q5K_HEAD_PREFETCH` to return to the default. Only the exact value `1` enables it. It requires the active AVX-VNNI kernel (not plain AVX2 or the AVX-512 path), one position in an ordinary all-logits decode pass, one sequence, and a separate 248320 × 2048 Q5_K output on CPU. Prompt evaluation, multi-token verification, MTP or assistant heads, subset vocabularies, tied embeddings and accelerator projections keep their existing paths.

### Windows CPU check

The figures below are **projection time**, measured on a Core i9-13900HK using a MinGW GCC 16.2.0 CPU release build. Each row has 84 paired trials with matching synthetic Q8_K inputs. Trials alternate which implementation runs first. The times are separate medians. Time saved is the median of the per-pair relative time differences, so it need not equal the difference between the two displayed medians.

| Qwen4 output | Threads | Standard (ms) | Opt-in (ms) | Time saved | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 1 | 24.810 | 23.798 | 4.03% | 77/84 |
| Lite | 1 | 25.192 | 24.038 | 4.28% | 72/84 |
| Full | 2 | 12.848 | 12.394 | 3.52% | 80/84 |
| Lite | 2 | 13.193 | 12.713 | 3.60% | 74/84 |

All 83,435,520 timed FP32 comparisons between implementations were bitwise equal and finite. For each matrix and thread count, 24 additional stock-versus-stock pairs showed a median difference below 0.63% in absolute value. Each run read only one 333.4375 MiB output matrix. This test excludes the rest of the model, token selection and end-to-end generation. Measure again on the intended hardware before enabling the option.

The small [dispatch and boundary test](../tests/test_q5k_head.c) needs no GGUF. On a suitable CPU, run it once with normal kernel selection and again with `JANAS_KERNELS=avx2` to check fallback. See the [scope and checks](superpowers/specs/2026-12-30-q5k-head-design.md).

## Dynamic slots and hot IQ2 copies

For **Windows x86-64, CPU, one guarded Qwen4-HC GGUF text session**, start with the guard settings above. The two switches below default to `0`. Use the same shell for preflight and the eventual open.

| `JANAS_EXPERT_DYNAMIC` | `JANAS_HOT_IQ` | What changes |
| --- | --- | --- |
| 0 | 0 | Existing cache and warm-up policy. |
| 1 | 0 | Charge the actual aligned GGUF read span for each layer. |
| 0 | 1 | Charge the maximum raw slot size. Prepare frequently used IQ2 matrices when AVX-VNNI and space are available. |
| 1 | 1 | Charge each layer at its own size and share the same limit with prepared copies. |

Example for a metadata-only check with both options, after setting `$model`, `$probe` and the guard settings above.

```powershell
$env:JANAS_EXPERT_CLASSES = 'off'
$env:JANAS_EXPERT_DYNAMIC = '1'
$env:JANAS_HOT_IQ = '1'
& $probe $model --ctx 50000 --kv 8 --cache-mib auto --json
```

To disable either option set its value to `'0'` before opening a **new** session. If `JANAS_EXPERT_CLASSES=full` is requested and the full grouped layout fits, it takes precedence over both options. A guard mismatch or unsupported model is an error. When only hot IQ is requested and the active kernel lacks AVX-VNNI, the loader keeps its ordinary path. With dynamic placement selected it can still use per-layer pages. The loader reports an inactive hot path when no compatible view can fit alongside its full packet of raw experts. A positive status means that packing is eligible. Actual use still depends on routing and spare space. No option changes the GGUF, the selected experts, the context or the KV format.

### What the limit means

The guard fixes one byte budget at open. During inference, the cache reuses stable virtual addresses and commits or releases the page-aligned prefix of each slot. All hits and pending reads in a packet stay protected. If a complete pass asks for more bytes than fit, replacement takes the order of the layers into account. The cache reads on demand and disables background filling and speculative expert reads. Switching from an already warm baseline can therefore change cold-start latency.

The limit covers **committed raw weight pages plus committed IQ copies**. Index memory is part of the guard's separate runtime allowance. An address reservation is larger than the committed part when several sizes coexist. The process also needs memory for the resident region, context and runtime. The ceiling stays fixed even if the free memory reported by Windows changes during generation.

* `used_bytes` is the effective expert-page limit after page rounding and caps. Under partial placement `slots` counts the number of maximum-size raw slots that fit. Smaller layers may fit more. If all raw experts fit, the estimate counts every key.
* With either option, `planned_layout` is `paged-dynamic`, `paged-fixed` or `full`. `cache_index_allowance_bytes` is already included in `components.margin_bytes`. Do not add it twice.
* `hot_iq_ceiling_bytes` bounds possible copies within `used_bytes`. It is zero on the grouped path. A positive ceiling alone says nothing about kernel support, current free pages or the frequency of eligible hits.
* `janas_llm_memory` reports current raw plus prepared expert bytes. `janas_llm_monitor` reports occupied raw slots and their mean raw size. The internal address count can be higher. These numbers describe the expert cache, separate from process working set and physical SSD traffic.

### When IQ2 acceleration helps

Only ready hits for one-token products count, including a one-token prompt fragment. After 16 hits on the same slot, a compatible IQ2_XXS, IQ2_XS or IQ2_S matrix can be prepared as an IQ2_T view for the AVX-VNNI kernel. The other projections can still read the raw slot. A long idle interval resets qualification. Multi-token products keep using raw matrices. Packing failure, incompatible formats or lack of space also leave the raw path available.

For the out-of-place views, Windows x86-64 GNU-compatible builds can decode four lookup indices together using AVX2 and BMI2. The check is local to the packer. Without either instruction set it uses the standard converter. The old in-place IQ_FAST path is unchanged. Preparing several views on the same request can cost more than an ordinary hit, even when later products become faster. Include the qualifying requests and the conversion itself in timings.

Prepared copies use spare pages up to one eighth of the budget. A copy never evicts a raw expert. Incoming raw data takes priority, and eviction invalidates all copies associated with a slot. If every raw key fits, the ceiling also protects space for that complete placement. With an exact-fit budget the ceiling is zero. Manual headroom can provide space for copies up to an effective total of 8/7 of full raw placement. Automatic sizing stays within the ordinary maximum-size layout. For example, 9 GiB minus 9,437,184,000 bytes of raw experts leaves at most 216 MiB for copies.

Set `JANAS_CACHE_VERBOSE=1` to see `built`, `uses`, `dropped`, `refused` and the remaining copy bytes at teardown of an active hot cache. The first use is included in `uses`. Look for actual uses before attributing a speed change to packing. Compare the same input and budget on the same kernel. Repeated experts with spare room are the intended case. Uniform slot sizes, a full cache, frequent changes in routing or short sessions may yield no gain.

## Reproduce the checks

Use the [Windows CPU build and PLE instructions](windows-ple.md#reproduce-without-a-model-download) first. Then, from the source root in the same MinGW-w64 shell with Python 3.10+ and GCC:

```sh
(
    test_dir="$(mktemp -d)" || exit 1
    export TMPDIR="$(cygpath -m "$test_dir")"
    for t in test_win_budget test_gguf_overlapped test_gguf_classes \
             test_expert_pages test_expert_iq_view; do
        "bin/x86_64-windows/$t.exe" || exit 1
    done
    python -B tests/ple/budget.py || exit 1
    python -B tests/ple/guard.py || exit 1
    python -B tests/ple/combined.py || exit 1
    python -B tests/ple/dynamic.py || exit 1
    rmdir "$test_dir"
)
```

The budget test uses synthetic snapshots at the exact limit and one byte below it. The CLI test creates JNS, split GGUF and vision companion fixtures and verifies that the input files stay unchanged. The guard test links with GNU `--wrap` hooks to exercise the real API with simulated pressure and failed reservations. Its inputs are tiny generated models.

The combined test generates a three-layer GGUF with three expert sizes and a second file with zeroed experts. For each Windows I/O path it exercises all eight switch combinations at the same cache budget, then checks the one-byte boundary and automatic sizing. It compares all expert matrix bytes, six positions of logits and two greedy tokens against a reference with ordinary PLE allocation. Windows mapping and file modes are checked directly. The allocation guard samples real counters, so run on a machine with headroom for a small test process. None of these tests measures full-model generation speed.

The dynamic test uses generated GGUF files with one and eight active experts per layer. It checks all four settings, both Windows read paths and forced AVX2 fallback. It compares all logits and greedy output against the baseline, verifies that zeroing the IQ2 contribution changes the reference, changes routing, then submits a multi-token prompt. It also checks actual page states with `VirtualQuery`, packing failure and retry, page rounding, space for a view alongside a full packet, full layout precedence and admission one byte below the second RAM and commit thresholds. The synthetic and real-weight test scopes are different. See [the design and acceptance criteria](superpowers/specs/2026-12-29-dynamic-experts-design.md).

The view test also checks 256 combinations of input and output offsets for all three IQ2 formats. Each byte, including scale and padding, must match the ordinary converter. On a busy Windows host the synthetic integration suites may spend much of their time synchronizing the worker pool. A test-only CPU affinity limit can help separate scheduling delays from a correctness failure. Record the selected CPUs when comparing runs.

### Repeat only the two generated-model suites with a smaller CPU set

If a small fixture exceeds its timeout on a busy hybrid CPU, keep the original result. In the same MinGW-w64 shell, with the same temporary directory setup, this diagnostic selects up to two already allowed logical processors for a new Python process and its children on single-group Windows x64. These can be siblings on one core. The parent shell, Janas binaries, fixture code, assertions and timeouts are unchanged. The printed mask identifies the tested configuration. A pass here leaves the original scheduling case unresolved.

```bash
python -B - <<'PY'
import ctypes as C
import subprocess
import sys

kernel = C.WinDLL("kernel32", use_last_error=True)
kernel.GetCurrentProcess.restype = C.c_void_p
proc = C.c_void_p(kernel.GetCurrentProcess())
def allowed():
    process, system = C.c_size_t(), C.c_size_t()
    if not kernel.GetProcessAffinityMask(proc, C.byref(process), C.byref(system)):
        raise C.WinError(C.get_last_error())
    return process.value

before = allowed()
mask = before & -before
rest = before ^ mask
mask |= rest & -rest
if not mask or not kernel.SetProcessAffinityMask(proc, C.c_size_t(mask)):
    raise C.WinError(C.get_last_error())
if allowed() != mask:
    raise RuntimeError("Unexpected CPU mask")
print("Test-only mask", hex(before), "->", hex(mask), flush=True)
for suite in ("combined", "dynamic"):
    subprocess.run([sys.executable, "-B", "tests/ple/" + suite + ".py"], check=True)
PY
```
