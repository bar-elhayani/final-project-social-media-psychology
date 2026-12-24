# BGU deployment patch

Upstream commit: `6ff22f7cb506b260c2936bedf7eb8193dc897c79`.

CPU setup job 25854764: 44/45 tests passed. scikit-learn 1.9.1 returns a one-dimensional prediction for one-target Ridge. The deployment fixes only the output array shape in `fit_predict` and preserves the same scores, model, alpha, scaling, clipping, cohort, and held-out lock. Re-run the full fixture suite before any real processing.

Deployment Python code SHA-256: `4dad4fb6972ecbe3042cc380edbe01ed41c00ca56086c4ae45dae4dcebc29fd9`.

Synthetic GPU job 25855083: Qwen loaded, but the batch-vs-individual check failed. PyTorch warned that deterministic CuBLAS requires `CUBLAS_WORKSPACE_CONFIG`. Set that environment variable before Python in `bar_common.sh`; measure differences without changing tolerances or the extraction configuration.

Team authorized implementation decisions on 2026-12-24. Diagnostic job 25855132: same batch repeated exactly, but multi-chunk and multi-author batching failed the unchanged 0.005 tolerances. Use an explicit serial extraction configuration (batch_size=1, author_batch_size=1), preserving all users, tokens, layers, model, precision, and controls. The smoke only checks batch equivalence if that batching mode is actually enabled; serial still requires repeatability, full token coverage and shape. Original fast config retained as provenance.

Serial deployment code SHA-256: `f256fc2033a9ed24ac5a80dcaac43e419260d4f3e1de2a1d97d549964e5bbc95`.

Team requested independent A3 held-out execution on 2026-12-24 before the A1 selection lock was complete. This is an explicit departure from the original team-wide test-opening order, not a claim that all three choices were locked. The A3-only early authorization path binds the original completed validation lock, manifest, unchanged extract/probe configurations and control hashes and both code versions. It preserves the original run ID and selection and the once-only started marker. The only Python changes after validation are authorization/entry-point checks and held-out report provenance; model extraction, Ridge fitting, scoring and data are unchanged. The default team-wide approval gate is retained. Do not use early test scores to select A1 or any other architecture. Record this chronology in the final comparison.

Early held-out authorization code SHA-256: `1d2ebaece0dca35017d299d2d1b6649cb945e2c5740febeb716daecdcf97004b`.

Early held-out job 25855879: all 46 tests passed, but the job failed before model loading when the feature store keyed by the new code identity did not contain the original training features. The held-out payload was opened internally before the failure, but no test model inference, features, predictions or metrics were produced (recovery verifies this). The fix reads training features from the exact locked old code identity, retains current identity for newly computed test features, and checks training completeness before opening test. Recovery preserves the failed start marker and approval, verifies the failed job and absence of test artifacts, and binds the new code revision to the original lock without reselection. Patched code SHA-256: `95a14c54c32e670347664c25fa30a77f65379c25aecddea97a6c899370250007`.
