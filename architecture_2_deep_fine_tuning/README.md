# A2 — Deep Fine-Tuning (Hierarchical Transformer)

Owner: Bar

Supervised prediction of the five continuous Big Five scores from the user's comments, using a hierarchical RoBERTa encoder, token-weighted pooling and a regression head. F0 trains only the regression head, F1 fine-tunes the last two transformer blocks and the head, and F2 trains LoRA adapters and the head.

## Files and reproduction

Run commands from this directory, not the integrated repository root.

- [Model, variants, setup and reproducibility](src/finetune/README.md)
- [Implementation](src/finetune/)
- [Shared benchmark code](src/benchmark/) and [protocol](docs/pandora_benchmark_protocol.md)
- [Synthetic and integration tests](tests/finetune/)
- [BGU/Slurm instructions](cluster/arch2/README.md)
- [Final experiment results and statistical analysis](docs/architecture2_results.md)
- [Aggregate machine-readable results](benchmark/experiments/architecture2/)

The experiment and statistical reports are carried directly from the original source; they are not recomputed by this repository integration. The selected F1 configuration, held-out evaluation and analysis are documented in the results report. Use the separately approved manifest and pinned model/tokenizer artifacts; never commit either private data or model weights.
