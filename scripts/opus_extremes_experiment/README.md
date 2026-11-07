# Opus zero-shot extremes experiment

Scripts for the experiment documented in `docs/opus_zero_shot_extremes_experiment.md`.

Order: `select_extreme_users.py` (Colab, reads the large texts xlsx) -> `build_zero_shot_prompts.py` -> `run_opus_cli.py` (Claude Code CLI, free) -> `analyze_results.py`.
`label_opus_api_unused.py` is an API variant that was not run.
Raw comments live in `data/pandora/` (git-ignored) and are not committed.
