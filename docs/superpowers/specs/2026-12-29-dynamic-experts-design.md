# Experimental expert caching for Windows CPU inference

The initial target is one guarded Qwen4-HC GGUF session on x86-64 Windows. Under the existing RAM and commit check, make more use of a partial expert cache and spend less time on repeated single-token IQ2 products. Retain the old paths by default and keep the original model and its routing decisions intact.

## Decisions

* **Admission.** Keep one ceiling determined at open, including after a disk PLE fallback. Calculate a conservative budget using the largest slot and charge extra metadata separately. At runtime count both original data and accelerated copies toward that same expert-page ceiling. No live resizing of the ceiling or system policy changes.
* **Placement.** Fixed-size slots waste pages on mixed-size layers. Partitioning by size can strand capacity during changes in demand. A contiguous variable-size arena can require moves or extra evictions due to fragmentation. Use a single pool with stable virtual addresses and commit only a page-aligned prefix per occupied slot. Honor complete GGUF read spans. Preserve direct reads, the buffered path and their failure handling. Keep an existing eligible full-class placement when explicitly requested.
* **Safety.** Protect all hits and new reads for a request before handing out their addresses. Hold them through both phases of computation. No background filling, read-ahead, accelerator imports or in-place IQ conversion on this path. Failed reads must settle and leave no partial data mapped as a hit. Monitor actual committed bytes separately from reserved addresses.
* **Copies.** Run the same page manager with maximum slot sizes when only IQ acceleration is selected. Consider preparing only repeatedly used, compatible IQ2 matrices for single-token products on AVX-VNNI. Keep raw slots readable and use a temporary matrix view per run. A copy expires with its raw slot. If a copy cannot be prepared safely, compute from the original weights.

## Comparison

Test normal placement, dynamic placement, IQ alone and both. Include a separate fixed-page control. Cap prepared copies at one eighth of the budget and preserve the ability to hold every raw slot if all fit. Compare a spare-space policy with a policy that can displace cold slots when hit rates are high and releases copies under pressure. Use at least five paired repetitions with alternating order and include the cost of preparation and reads. Prefer spare space unless adaptive placement achieves a median paired speed ratio of at least 1.05 on a full cache with locality, adds at most 5% logical read bytes on each trace and slows the switching and low-reuse traces by at most 10%.

Check exact raw bytes, matrix products, logits and greedy token IDs. Include a control that changes the output when expert contributions are zeroed. Exercise changing sizes, repeated IDs, protected hits, allocation and I/O failures, retry, and accounting against actual Windows pages. A trace demonstrates the result for that workload only. Model-wide throughput requires a separate end-to-end measurement.
