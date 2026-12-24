# A1 status (24 December 2026)

**In progress. No final prediction results yet.**

- Implementation and adaptation to the shared benchmark are complete.
- Train smoke job `25856178` failed the coverage and quote gates. Cause: stage P output was truncated at 600 tokens
  in C3/C4; stage E quotes were often longer than fifteen words.
- Fix: P limit raised to 1400, clearer quote instructions in `prompts/E.txt`, and a P repair message listing the
  required evidence IDs. Gate thresholds are unchanged. 20 tests pass.
- A new smoke run (job `25856820`) and a [preliminary C1/C2 run](preliminary/README.md) are running.
- The 30-user pilot, validation selection, configuration freeze and final held-out run are not done.

Sources: Yahli's `6082e68` with BGU deployment changes ([provenance](INTEGRATION_SOURCE.txt)); Yahli's later
snapshot `16bded0` is kept under `yahli_upstream/` ([version notes](UPSTREAM_VARIANTS.md)).
