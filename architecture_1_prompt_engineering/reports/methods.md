# TraitScope | Evidence-grounded persona and questionnaire reasoning
Ben-Gurion University of the Negev · Architecture 1 · Methods and implementation report

**Status on 21 December 2026** — Pre-experimental. No PANDORA inference, GPU pilot, human relevance study, validation selection or locked test has been run. This report documents the design and verification to date. Empirical conclusions remain open.

## Abstract

A frozen language model may compress scores when directly estimating personality. An intermediate behavioral representation could focus attention on observable actions, while a questionnaire may impose a more consistent output scale. Either step could also discard predictive signal. This implementation separates those effects in a factorial design with one additional ablation. The unit of analysis is the individual author. The target is agreement with continuous self-report, without claims about clinical validity.

## Design and hypotheses

H1 predicts positive macro Pearson difference C4 minus C1. H2 concerns the contribution of representation and response format. The conditional effects are C3 minus C1 and C4 minus C2 for representation, and C2 minus C1 and C4 minus C3 for format. The interaction is (C4 − C3) − (C2 − C1). C4 minus C5 measures the contribution of explicitly representing contradictory and missing information. Subtraction is on the metric scale. A negative MAE difference favors the first method. Null or reversed effects will be reported.

| Condition | Representation | Readout | Calls before retry |
|---|---|---|---:|
| C1 | Ordered segments | Direct | 1 |
| C2 | Ordered segments | Five mixed blocks | 5 |
| C3 | Evidence and profile | Direct | 3 |
| C4 | Same evidence and profile | Five mixed blocks | 7 standalone, 5 incremental |
| C5 | Independent reduced schema | Five mixed blocks | 7 |

The five paths require 21 distinct generations per author before repairs. Selection and the separate repeat diagnostic are outside this count. Qwen3-4B runs frozen in NF4 with FP16 computation, greedy decoding, no thinking mode and no gradients. Limits after the Train-smoke correction are 1,800 tokens for evidence, 600 for profile, 200 per questionnaire block and 160 for direct scores. Evidence extraction receives literal ordered spans of at most fifteen words, without discarding words; direct conditions retain the original comments. The direct limit and cap of ten extracted observations are initial engineering choices. Check truncation and coverage on Train before proceeding. Each failed format receives at most one fresh attempt with fixed corrective guidance, except Q, which permits two retries with explicit item IDs. Context overflow and runtime errors remain visible.

## Evidence and measurement

Each excerpt must be a case-sensitive contiguous substring of its referenced segment, with one to fifteen whitespace-delimited words. Rejected observations never enter the profile. The full path reconstructs opposing directions and unsupported domains from surviving records. Profiles carry an observation per reference. The ablation omits explicit conflict and missing-domain fields and uses a distinct cache. Neutral questionnaire handling remains common. Exact matching establishes textual provenance only. Human review is needed for relevance, context and fidelity of generated observations.

The item bank comes from the [official IPIP Big-Five Factor Markers](https://ipip.ori.org/newBigFive5broadKey.htm), selecting only ten-item scales. Intellect or Imagination maps to O. Each of five seed-42 blocks contains two items per factor. Unsupported answers are 3 with basis none. For negative keys use 6 minus the response. Map ten keyed values to 2.5 times the sum minus 25. Subtract the resulting Emotional Stability score from 100 exactly once. This produces rescaled raw scores. There is no item-level target for the proposed model ratings.

## Analysis

The data lead supplies the sole approved release. The input interface is provisional until verified against the shared branch. No author resampling or text selection defines an alternative release. The smoke and pilot groups are Train-only. Validation selects prompts via the prespecified rule in README. The locked Test is reserved for final evaluation.

For each dimension, report Pearson, Spearman with average ranks, MAE, RMSE and raw coverage. The macro statistic is the arithmetic mean over all five dimensions. A constant column makes its correlation and corresponding macro undefined. The evaluator draws 2,000 paired user samples with replacement, seed 42, and reports percentile intervals and counts of defined draws. It records per-trait population standard deviations, means, compression ratios and missing counts. The Train-mean constant supplies the reference. An imputed analysis and an all-condition paired complete-case analysis are separate. No calibration is fitted. The official missing-score policy and shared schema require verification.

## Verification and limitations

Synthetic checks exercise hand-computed scoring extremes, quote rejection, interruption recovery, simulated GPU errors, exact cache use, stage isolation, approval gates and paired statistics with known relationships. Simulated generation cannot measure model compliance, GPU speed or accuracy. A release-specific results section is generated under the private test directory only after locked evaluation.

Instrument heterogeneity, self-report noise, limited author text, possible model exposure to Reddit during pretraining and selection over prompts limit interpretation. Unsupported answers pull estimates toward the midpoint. A narrow prediction distribution may coexist with useful rank ordering. Inspect both error and correlation and report failure rates before drawing conclusions. A positive association does not identify a psychological cause. No comparison to other architectures is available.

## Sources

The supplied TraitScope Plan 1 Reasoning and TraitScope Architecture Options define the proposed design. The [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B) identifies the backbone. The official IPIP key above determines item text and direction. No prior team measurements are reported as findings of this implementation.
