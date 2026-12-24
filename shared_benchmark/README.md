# Shared PANDORA benchmark

**One benchmark for every architecture:** 1,143 users, with 800 train, 172 validation and 171 held-out test users. The approved manifest and labels are kept private; this repository must not contain them. See [data handling](DATA.md).

The canonical code and protocol were developed on the `bar` branch. For the integrated layout, follow these paths:

- [Benchmark protocol](../architecture_2_deep_fine_tuning/docs/pandora_benchmark_protocol.md)
- [Manifest contract](../architecture_2_deep_fine_tuning/docs/benchmark_manifest_contract.md)
- [Benchmark code and builder](../architecture_2_deep_fine_tuning/src/benchmark/)
- [Configuration files](../architecture_2_deep_fine_tuning/benchmark/configs/)
- [A1 contract snapshot](../architecture_1_prompt_engineering/shared_benchmark/)
- [A3 contract snapshot](../architecture_3_linear_probing/src/benchmark/)

The A1, A2 and A3 versions of `contract.py` and `splits.py` are byte-identical in the integrated source snapshot. Their copies are intentional: the original architectures were executed independently, and changing imports or relocating modules within them would alter the experimental source. Any future contract change must be coordinated across all architectures and versioned; do not edit an individual copy in isolation.
