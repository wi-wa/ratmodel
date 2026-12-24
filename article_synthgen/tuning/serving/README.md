# Qwen4 inference measurements

- `additional-trials.json` collects 51 summaries from calibration, precision, streaming, concurrency and engine trials. A trial key identifies the historical series. Per-request content, paths on the host, worker IDs and profiler trace files are omitted. Per-rank metrics use local numeric indices.
- `provider-comparison.json` captures the five-model hosted experiment, including reported cost and validator counts. Provider error text is excluded.
- `gdn-sm80.json` records the kernel parity and batch timings.
- `verified-real-article-serving.json` covers the four-replica real-article benchmark and the exact settings of that test. Endpoints and host identifiers are omitted. Worker results retain their original order.
- `grouped-throughput.json` compares two short windows and includes 15 interval summaries. Grouping raised observed saves from 15,891 to 31,137 articles/hour and the prefix hit fraction from 0 to 0.770 in the compared windows. These values depend on the workload and warmup.
- `throughput-20261220.json` separates engine generation tokens, saved completions and training text. The new measurements use a single GPU.
- `high-yield-final.json` contains the finished six-GPU counters. The final generator used 512 streams and 8,192 prefill tokens per engine. The earlier benchmark used 640 and 4,096.

The grouped trials report engine output tokens per second. Training text counts use the Mix v3 tokenizer on the extracted articles and exclude JSON wrappers. Historical projections describe the benchmark period.
