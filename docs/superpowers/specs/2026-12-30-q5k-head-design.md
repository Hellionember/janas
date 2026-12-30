# Opt-in Q5_K output prefetch on Intel CPUs

## Goal

Test whether a longer prefetch distance helps the final projection for a single Qwen4 token without changing the model, matrix arithmetic, logits, sampling, or the default dispatch. The measured target is the full, separate Q5_K output matrix with 248320 rows of 2048 columns and 1408 bytes per row.

## Approaches

A global distance change affects unrelated kernels. Enabling a specialized path automatically would extend a result observed on one CPU to untested machines. Use an opt-in setting instead. Keep the existing dispatch unchanged when it is off or requirements fail.

## Scope

Mark the ordinary single-token CPU output projection explicitly. Only the AVX-VNNI Q5_K kernel should issue prefetch hints at 4096 bytes in place of its usual 2048. Handle the end of the matrix without prefetching outside the weight buffer. Keep shared dot-product arithmetic. Exclude accelerator partitions, other instruction paths, multiple vectors, alternate vocabulary heads, and speculative verification. Do not change any on-disk weight format or default configuration.

## Evidence required

Check actual dispatch and fallbacks in a CPU release build. Exercise finite synthetic data, compare every output bit, and inspect machine code. For each of the two target weight files, exercise the real output matrix in isolation with identical test inputs and alternate which path runs first. Report paired time differences separately for each file and reject any bit discrepancy. This measures the projection only. It cannot establish end-to-end throughput, model quality, or actual per-token latency. The installed server remains unchanged.
