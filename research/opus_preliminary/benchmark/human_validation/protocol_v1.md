# Human validation protocol (v1, proposal, nothing has been annotated)

Purpose: estimate how well a careful human reader can judge the AVERAGE Big Five profile of a group of anonymous Reddit
writers from the same text Opus sees, and compare humans with Opus and with the self-report group reference scores.
Human ratings are a second noisy measurement, NOT ground truth. The self-report reference scores stay the reference.

## Sample
- About 20 groups, balanced by gender (10 from male groups, 10 from female groups), drawn at random (seed 42) from one prepared
  run (default `main_v1`, the 100-words-per-user group text; any other run can be used with `--run-name`).
- The text shown to the annotators is exactly the comments block of the Opus prompt of that run (mixed presentation, numbered comments).
- Sampling uses no Big Five information and no model output.

## Annotators and blinding
- Two independent annotators who do not discuss groups until both finish. Each gets a separate packet and a separate CSV.
- Groups are shown under blind codes (H01...H20) in an order that differs per annotator; codes are not the experiment group ids.
- Annotators never see: gender, reference scores, Opus predictions, the other annotator's ratings, user names or the label source.
- Annotators must not look up the text on the internet or try to identify authors.

## Task (per group, per trait)
1. `rating_0_100`: your estimate of the GROUP AVERAGE for the trait on the same scale as the Opus prompt (50 = average adult;
   higher = more of the trait). Trait definitions are those of the Opus prompt (copied into every packet).
2. `confidence_1_5`: 1 = guess, 5 = very sure.
3. `insufficient_evidence_0_1`: 1 if the text does not allow any judgement for this trait (then the rating cell may stay empty).
4. `evidence_quote_max_25_words`: a short quotation (at most 25 words) that supports the rating. Optional but expected when confidence >= 3.
5. `notes`: free text.
Rate the traits in the order given; finish one group before starting the next; do not go back after seeing later groups.

## Analysis (human_agreement.py)
- Agreement between annotators per trait: Pearson, Spearman, MAE, ICC(2,1), plus agreement on the insufficient-evidence flag (Cohen's kappa).
- Human mean (average of the two annotators) vs the group reference scores, and vs Opus predictions for the same groups (same metrics as
  the main evaluation; with only about 20 groups, confidence intervals are wide and are reported, not hidden).
- Opus vs reference on the same 20 groups, so that the three comparisons use the same groups.
- Rows with insufficient evidence are excluded pairwise and counted.

## Privacy
Packets contain raw Reddit text and live only under `data/pandora/group_experiment/human_validation/` (git-ignored).
The mapping blind code -> group id is private. Do not share packets outside the project team.
