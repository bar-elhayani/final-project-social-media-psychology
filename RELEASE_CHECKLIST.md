# Integration and release checklist

Initial local integration candidate on 24 December 2026.

- [x] Keep original checkout, branches and running jobs untouched.
- [x] Separate A1, A2 and A3 code and original relative paths.
- [x] Keep common benchmark provenance and independent environments.
- [x] Keep preliminary Opus research separate; omit participant-level predictions from the candidate.
- [x] Include committed A2 aggregate validation and held-out results.
- [x] Verify the three copies of `contract.py` and `splits.py` are byte-identical.
- [x] Validate syntax of 125 Python files, 26 shell/Slurm files and 22 JSON files; verify new overview links and unchanged transferred source/configuration files. Preserve original CSV line endings and pre-existing source whitespace for provenance.
- [x] Fetch live remote heads (`main`, `bar`, `yahli`, `menashko`); preserve Yahli’s newer independently developed source snapshot without replacing the active deployment.
- [ ] Refresh A1 source and aggregate reports after the final verified experiments, or accurately label its actual unfinished status if the deadline arrives first.
- [ ] Attach A3 machine-readable aggregate artifacts (team-reported numbers are published); label old PREPARE reports as historical.
- [ ] Confirm team agreement on the comparison protocol, actual lock chronology, metric definitions and significance reporting; never use early held-out scores for tuning.
- [ ] Run per-architecture tests in the pinned environments and record the results. The local integration checks do not replace original scientific runs or GPU tests.
- [ ] Review all staged artifacts for participant identifiers, raw evidence, user-level predictions, private approvals, secrets and credentials.
- [ ] Publish the integrated source to `main` using a fast-forward only (team request); retain all personal branches. Update pending experiment reports in later commits.
