# Architecture 2: supervised hierarchical Transformer

Predicts the five Big Five scores (O, C, E, A, N) of a user from the text of their comments.

## Model
1. A user's comments are tokenized and packed into chunks of at most 512 tokens (`chunking.py`). Nothing is
   truncated, and every content token appears once.
2. A shared `roberta-base` encoder (pinned revision, verified by hash) encodes each chunk.
3. Two mean poolings (`pooling.py`): over content tokens within a chunk, then over a user's chunks weighted by
   their token counts.
4. A shared regression head outputs five values. Targets are mapped from 0..100 to 0..1; predictions are mapped
   back without clipping. Loss: mean squared error over users and traits.

The unit of training and evaluation is the user, not the chunk.

## Variants
| | Trainable | Learning rates |
|---|---|---|
| F0 `frozen` | head | head 1e-3 |
| F1 `partial` | last 2 Transformer blocks, head | encoder 2e-5, head 1e-3 |
| F2 `lora` | LoRA (r=8, alpha=16, dropout 0.05) on query and value in all blocks, head | LoRA 1e-4, head 1e-3 |

Common: 10 epochs at most, early stopping patience 3 on validation macro Pearson, effective batch 16 users with
gradient accumulation, weight decay 0.01, gradient clipping 1.0, seed 42. These are initial values, not tuned.
F2 has 294,912 LoRA and 5,381 head parameters.

## Shared benchmark
See [the protocol](../../docs/pandora_benchmark_protocol.md) and
[the manifest contract](../../docs/benchmark_manifest_contract.md): 1,143 users, 800/172/171, about 1,000 words
per user, seed 42. The manifest is `proposed`: approval by the other team members is not yet recorded.
Training requires an `approved` manifest and its hash. Data, manifests, secrets, predictions, weights and
checkpoints never go into git.

## Code
| Path | Content |
|---|---|
| `src/benchmark/` | manifest contract, split checks, PANDORA builder (standard library only) |
| `src/finetune/` | chunking, model, LoRA, training, checkpoints, `cli.py`, `feasibility.py` |
| `tests/finetune/` | synthetic-data tests |
| `benchmark/configs/` | protocol configuration and subreddit lists |
| `cluster/arch2/` | Slurm scripts |

## Setup
Python 3.13 and `requirements-arch2.txt`. The tokenizer and encoder directories are downloaded separately and
verified on load.

## Tests
    python -m unittest discover -s tests/finetune -t tests/finetune

Set `TRAITSCOPE_ROBERTA_DIR` and `TRAITSCOPE_ENCODER_DIR` to include the tests that use the real files.

## Training and evaluation
    python -m src.finetune.cli data-stats --manifest-dir M --manifest-hash H --tokenizer-dir T
    python -m src.finetune.cli train --mode frozen|partial|lora --manifest-dir M --manifest-hash H \
        --tokenizer-dir T --encoder-dir E --output-dir RUN --device cuda --seed 42 --physical-batch-size B
    python -m src.finetune.cli compare RUN_F0 RUN_F1 RUN_F2
    # once, after every model choice is fixed:
    python -m src.finetune.cli evaluate-test --run-dir RUN --confirm-final-test \
        --manifest-dir M --manifest-hash H --tokenizer-dir T --encoder-dir E

`train` selects the best validation epoch, re-evaluates that checkpoint and writes `summary.json`. Running the
same command again resumes. It never reads the test split.

## Cluster
See [cluster/arch2/README.md](../../cluster/arch2/README.md): environment, transfer, the synthetic GPU
feasibility job (users of 3, 4, 6 and 8 chunks) and one job per variant. Nothing is submitted automatically.

## Validation so far (synthetic data only; no performance results)
- F2 acceptance on the Mac: 274 tests, 269 passed, 5 CUDA skips. The synthetic F0, F1 and F2 runs passed, all
  LoRA adapters were updated and frozen parameters were unchanged.
- Independent review of the experiment tools: 290 tests, 277 passed, 13 hardware skips.
- After the word-range rule (cloud CPU, stand-in model files): 292 tests, 278 passed, 13 skips and 1 expected
  failure, the check that pins the real weights.
- Not done: any CUDA run, the Slurm jobs, training on PANDORA.
