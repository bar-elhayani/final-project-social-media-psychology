"""Build the shared benchmark manifest from the raw PANDORA files. Standard library only.

    python -m src.benchmark.pandora audit   ...   aggregate statistics for the team's decisions
    python -m src.benchmark.pandora build   ...   write a manifest with status "proposed"
    python -m src.benchmark.pandora approve ...   copy it as "approved" and print its hash

The comments file is read once, as a stream, into a SQLite file that must lie
outside any git tree (it holds usernames and text; delete it when done).
Every printed line and report is aggregate: no usernames, text or single scores.
The protocol follows docs/week1_benchmark_definition.md; everything the team has
not decided is a configuration value.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contract import BenchmarkRecord, TRAIT_ORDER, load_manifest, pseudonymize, write_manifest
from .splits import SPLITS

ROOT = Path(__file__).resolve().parents[2]
TRAIT_COLUMNS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")  # TRAIT_ORDER
MIN_CELL = 5  # smaller counts are reported as "<5"
# Terms the existing leak regex does not cover. Counted by the audit, applied only if configured.
CANDIDATE_PATTERNS = (r"(?i)\bemotional stability\b", r"(?i)\b(truity|understand ?myself|ipip|hexaco)\b",
                      r"(?i)\b(introver\w*|extrover\w*|extraver\w*)\b")
_FLAG_SIX, _FLAG_LIST, _FLAG_LEAK, _FLAG_EXTRA = 1, 2, 4, 8
_SIX = frozenset({"mbti", "intp", "entp", "infj", "intj", "infp"})


class BuildError(RuntimeError):
    """The benchmark cannot be built as configured. Messages hold no personal data."""


def cell(count: int) -> int | str:
    return "<5" if 0 < count < MIN_CELL else count


def _hash_int(*parts: Any) -> int:
    text = "|".join(str(p) for p in parts).encode("utf-8", "surrogatepass")
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "big")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def outside_git(path: str | Path, what: str) -> Path:
    path = Path(path).expanduser().resolve()
    if any((p / ".git").exists() for p in (path, *path.parents)):
        raise BuildError(f"{what} must be outside git working trees")
    return path


def load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    ratios = config["split"]["ratios"]
    if len(ratios) != 3 or min(ratios) <= 0 or abs(math.fsum(ratios) - 1) > 1e-6:
        raise BuildError("split.ratios must be three positive numbers summing to 1")
    if config["labels"]["harmonization"] != "none":
        raise BuildError("only harmonization 'none' is implemented")
    if config["budget"]["selection"] != "seeded_random_whole_comments":
        raise BuildError("only selection 'seeded_random_whole_comments' is implemented")
    budget = config["budget"]
    if not 0 < budget["min_selected_words"] <= budget["words_per_user"] <= budget["max_selected_words"]:
        raise BuildError("budget needs 0 < min_selected_words <= words_per_user <= max_selected_words")
    if config["split"]["method"] not in ("stratified_by_test_and_label_type", "random"):
        raise BuildError("unknown split.method")
    return config


def leak_regex(source: str | None) -> re.Pattern | None:
    """``LEAK`` exactly as the original experiment defines it, read from that file."""
    if not source:
        return None
    path = Path(source) if Path(source).is_absolute() else ROOT / source
    tree = ast.parse(path.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {"re": re}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("TYPES", "LEAK")):
            exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), namespace)
    if "LEAK" not in namespace:
        raise BuildError("LEAK was not found in the configured source file")
    return namespace["LEAK"]


def subreddit_list(name: str | None) -> frozenset[str]:
    if not name:
        return frozenset()
    spec = json.loads((ROOT / name).read_text(encoding="utf-8"))
    if len(spec["subreddits"]) != spec["expected_count"]:
        raise BuildError("the subreddit list has the wrong length")
    return frozenset(s.casefold() for s in spec["subreddits"])


# --- labels -------------------------------------------------------------------

def read_profiles(path: Path, config: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], Counter]:
    """Authors with complete, allowed, in-range labels, and a count of the rest."""
    labels = config["labels"]
    low, high = labels["score_min"], labels["score_max"]
    excluded_types = set(labels["exclude_label_types"])
    inverted = set(labels["invert_neuroticism_for_tests"])
    users: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    funnel: Counter = Counter()
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"author", "type", "test_name", *TRAIT_COLUMNS} - set(reader.fieldnames or ())
        if missing:
            raise BuildError(f"profiles file lacks columns: {', '.join(sorted(missing))}")
        for row in reader:
            funnel["profile_rows"] += 1
            author = row["author"].strip()
            if not author or author.casefold() in seen:
                funnel["missing_or_repeated_author"] += 1
                continue
            seen.add(author.casefold())
            try:
                scores = [float(row[c]) for c in TRAIT_COLUMNS]
            except ValueError:
                funnel["incomplete_big_five"] += 1
                continue
            if any(math.isnan(s) for s in scores):
                funnel["incomplete_big_five"] += 1
                continue
            funnel["complete_big_five"] += 1
            kind, test = row["type"].strip().casefold(), row["test_name"].strip().casefold()
            if kind in excluded_types:
                funnel["excluded_label_type"] += 1
            elif not kind and not labels["keep_missing_label_type"]:
                funnel["excluded_missing_label_type"] += 1
            elif not all(low <= s <= high for s in scores):
                funnel["score_out_of_range"] += 1
            else:
                if test in inverted:
                    scores[4] = low + high - scores[4]
                users[author] = {"scores": tuple(scores), "test": test or "(missing)", "type": kind or "(missing)"}
    funnel["label_eligible"] = len(users)
    return users, funnel


# --- the one streaming pass ----------------------------------------------------

def scan_comments(
    comments: Path, users: Mapping[str, Any], config: Mapping[str, Any], work_dir: Path
) -> tuple[sqlite3.Connection, Counter]:
    """Keep the label-eligible users' comments that pass the user-independent rules.

    Which subreddit list and leak rules apply is stored as flags, so changing
    them does not need another pass. The file is reused when nothing that
    affects the pass has changed.
    """
    text = config["text"]
    work_dir.mkdir(parents=True, exist_ok=True)
    listed = subreddit_list(text["personality_subreddits_file"])
    leak = leak_regex(text["leak_regex_source"])
    extra = [re.compile(p) for p in CANDIDATE_PATTERNS]
    stat = comments.stat()
    key = hashlib.sha256(json.dumps(
        [1, str(comments), stat.st_size, stat.st_mtime_ns, sorted(users), sorted(listed),
         leak.pattern if leak else None, text["language"], text["min_words_per_comment"],
         text["strip_quoted_lines"], text["collapse_whitespace"]]).encode()).hexdigest()
    database = work_dir / "comments.sqlite"
    if database.exists():
        connection = sqlite3.connect(database)
        try:
            row = connection.execute("SELECT key, funnel FROM meta").fetchone()
        except sqlite3.DatabaseError:
            row = None
        if row and row[0] == key:
            return connection, Counter(json.loads(row[1]))
        connection.close()
        database.unlink()

    connection = sqlite3.connect(database)
    connection.executescript(
        "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;"
        "CREATE TABLE c(author TEXT, ts INTEGER, cid TEXT, flags INTEGER, words INTEGER, norm INTEGER, body TEXT);"
        "CREATE TABLE meta(key TEXT, funnel TEXT);")
    funnel: Counter = Counter()
    batch: list[tuple] = []
    csv.field_size_limit(1 << 30)
    with comments.open(encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        try:
            at = [header.index(n) for n in ("author", "body", "created_utc", "subreddit", "lang", "id")]
        except ValueError:
            raise BuildError("comments file lacks a needed column") from None
        width = max(at) + 1
        for row in reader:
            funnel["comment_rows"] += 1
            if funnel["comment_rows"] % 2_000_000 == 0:
                print(f"  {funnel['comment_rows']:,} rows read", file=sys.stderr, flush=True)
            if len(row) < width:
                funnel["malformed_rows"] += 1
                continue
            author, body, created, subreddit, lang, cid = (row[i] for i in at)
            author = author.strip()
            if author not in users:
                continue
            funnel["rows_of_label_eligible_users"] += 1
            if lang != text["language"]:
                funnel["other_language"] += 1
                continue
            body = body.strip()
            if text["strip_quoted_lines"]:
                body = "\n".join(line for line in body.split("\n")
                                 if not line.lstrip().startswith((">", "&gt;"))).strip()
            if body in ("", "[deleted]", "[removed]"):
                funnel["deleted_removed_empty"] += 1
                continue
            if text["collapse_whitespace"]:
                body = " ".join(body.split())
            words = len(body.split())
            if words < text["min_words_per_comment"]:
                funnel["too_short"] += 1
                continue
            sub = subreddit.strip().casefold()
            flags = ((_FLAG_SIX if sub in _SIX else 0) | (_FLAG_LIST if sub in listed else 0)
                     | (_FLAG_LEAK if leak and leak.search(body) else 0)
                     | (_FLAG_EXTRA if any(p.search(body) for p in extra) else 0))
            try:
                timestamp = int(float(created))
            except (ValueError, OverflowError):
                timestamp = 0
            norm = _hash_int(" ".join(body.casefold().split())) - (1 << 63)  # fits SQLite's signed integer
            batch.append((author, timestamp, cid, flags, words, norm, body))
            funnel["usable_comments_before_filters"] += 1
            if len(batch) >= 20_000:
                connection.executemany("INSERT INTO c VALUES (?,?,?,?,?,?,?)", batch)
                batch.clear()
    connection.executemany("INSERT INTO c VALUES (?,?,?,?,?,?,?)", batch)
    connection.execute("CREATE INDEX by_author ON c(author)")
    connection.execute("INSERT INTO meta VALUES (?,?)", (key, json.dumps(funnel)))
    connection.commit()
    return connection, funnel


def shared_texts(connection: sqlite3.Connection) -> frozenset[int]:
    """Exact comment texts written under more than one username."""
    return frozenset(r[0] for r in connection.execute(
        "SELECT body FROM c GROUP BY body HAVING MIN(author) <> MAX(author)"))


def filtered_comments(
    connection: sqlite3.Connection, author: str, drop_mask: int, extra: Sequence[re.Pattern],
    shared: frozenset[str], counts: Counter,
) -> list[tuple[str, int, str, int]]:
    """One user's comments after filters and de-duplication: (id, words, text, norm). Earliest copy wins."""
    kept, seen = [], set()
    rows = connection.execute(
        "SELECT ts, cid, flags, words, norm, body FROM c WHERE author = ? ORDER BY ts, cid", (author,))
    for _, cid, flags, words, norm, body in rows:
        if flags & drop_mask & (_FLAG_SIX | _FLAG_LIST):
            counts["personality_subreddit"] += 1
        elif flags & drop_mask & _FLAG_LEAK:
            counts["leak_regex"] += 1
        elif any(p.search(body) for p in extra):
            counts["extra_leak_pattern"] += 1
        elif body in seen:
            counts["duplicate_within_user"] += 1
        elif body in shared:
            counts["shared_between_users"] += 1
        else:
            seen.add(body)
            kept.append((cid, words, body, norm))
    return kept


def select_comments(
    comments: Sequence[tuple[str, int, str, int]], author: str, seed: int, budget: int, tolerance: float | None
) -> list[tuple[str, int, str, int]]:
    """Whole comments in a seeded per-user random order until the budget is reached.

    With ``tolerance`` t, a comment that would take the total above
    ``budget * (1 + t)`` is skipped and the next one is tried. Without it, the
    comment that crosses the budget is included. Text is never cut.
    """
    order = sorted(comments, key=lambda c: (_hash_int(seed, author, c[0]), c[0], c[2]))
    cap = math.inf if tolerance is None else budget * (1 + tolerance)
    chosen, total = [], 0
    for comment in order:
        if total >= budget:
            break
        if total + comment[1] <= cap:
            chosen.append(comment)
            total += comment[1]
    return chosen


def range_violation(chosen: Sequence[tuple[str, int, str, int]], budget: Mapping[str, Any]) -> str | None:
    """Whether a user's selected words fall outside the accepted range (both ends included)."""
    total = sum(c[1] for c in chosen)
    if total < budget["min_selected_words"]:
        return "below_minimum"
    return "above_maximum" if total > budget["max_selected_words"] else None


# --- split ---------------------------------------------------------------------

def assign_splits(users: Mapping[str, Mapping[str, Any]], split: Mapping[str, Any]) -> dict[str, str]:
    """Deterministic and independent of the pseudonym secret.

    Users are ordered by stratum and then by a seeded hash; each takes the split
    that is furthest below its quota. Overall counts follow the ratios exactly
    (up to rounding) and each stratum closely.
    """
    stratified = split["method"] == "stratified_by_test_and_label_type"
    order = sorted(users, key=lambda a: (
        (users[a]["test"], users[a]["type"]) if stratified else (), _hash_int("split", split["seed"], a), a))
    counts = dict.fromkeys(SPLITS, 0)
    result = {}
    for position, author in enumerate(order, 1):
        name = max(SPLITS, key=lambda s: (split["ratios"][SPLITS.index(s)] * position - counts[s],
                                          -SPLITS.index(s)))
        counts[name] += 1
        result[author] = name
    return result


# --- aggregate statistics -------------------------------------------------------

def _summary(values: Sequence[float]) -> dict[str, float] | str:
    if len(values) < MIN_CELL:
        return "<5 users"
    quartiles = statistics.quantiles(values, n=4)
    return {"mean": round(statistics.fmean(values), 2), "sd": round(statistics.stdev(values), 2),
            "q25": round(quartiles[0], 1), "median": round(quartiles[1], 1), "q75": round(quartiles[2], 1)}


def label_statistics(users: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "users": len(users),
        "traits": {t: _summary([u["scores"][i] for u in users]) for i, t in enumerate(TRAIT_ORDER)},
        "test_name": {k: cell(v) for k, v in sorted(Counter(u["test"] for u in users).items())},
        "label_type": {k: cell(v) for k, v in sorted(Counter(u["type"] for u in users).items())},
    }


def direction_check(users: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per test: mean N and its correlation with A and C.

    Neuroticism normally correlates negatively with A and C. A test whose signs
    are positive may be reporting emotional stability instead.
    """
    groups: dict[str, list] = {"(all)": [u["scores"] for u in users]}
    for user in users:
        groups.setdefault(user["test"], []).append(user["scores"])
    out = {}
    for name, rows in sorted(groups.items()):
        if len(rows) < 20:
            out[name] = {"users": cell(len(rows)), "note": "too few to judge"}
            continue
        columns = list(zip(*rows))

        def correlation(i: int) -> float | None:
            try:
                return round(statistics.correlation(columns[4], columns[i]), 3)
            except statistics.StatisticsError:
                return None

        out[name] = {"users": len(rows), "mean_N": round(statistics.fmean(columns[4]), 1),
                     "corr_N_A": correlation(3), "corr_N_C": correlation(1), "corr_N_E": correlation(2)}
    return out


# --- commands -------------------------------------------------------------------

def _open(args: argparse.Namespace):
    config = load_config(args.config)
    profiles = Path(args.profiles).expanduser().resolve()
    comments = Path(args.comments).expanduser().resolve()
    work_dir = outside_git(args.work_dir, "the work directory")
    users, label_funnel = read_profiles(profiles, config)
    if not users:
        raise BuildError("no user has eligible labels")
    connection, comment_funnel = scan_comments(comments, users, config, work_dir)
    return config, profiles, comments, users, label_funnel, connection, comment_funnel


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    config, _, _, users, label_funnel, connection, comment_funnel = _open(args)
    shared = shared_texts(connection) if config["text"]["drop_texts_shared_between_users"] else frozenset()
    minimum = config["budget"]["min_usable_words"]
    listed = f"configured list ({config['text']['personality_subreddits_file']})"
    variants = {}
    for list_name, list_mask in ((listed, _FLAG_LIST), ("six communities", _FLAG_SIX), ("no exclusion", 0)):
        for leak_name, leak_mask in (("leak regex on", _FLAG_LEAK), ("leak regex off", 0)):
            eligible, outside = [], 0
            for author in users:
                kept = filtered_comments(connection, author, list_mask | leak_mask, (), shared, Counter())
                if sum(c[1] for c in kept) < minimum:
                    continue
                budget = config["budget"]
                chosen = select_comments(kept, author, config["split"]["seed"], budget["words_per_user"],
                                         budget["overshoot_tolerance"])
                if range_violation(chosen, budget):
                    outside += 1
                else:
                    eligible.append(users[author])
            variants[f"{list_name}, {leak_name}"] = {
                "eligible_users": len(eligible), "outside_selected_word_range": outside,
                "direction_check": direction_check(eligible)["(all)"]}
    candidates = connection.execute("SELECT COUNT(*) FROM c WHERE flags & ?", (_FLAG_EXTRA,)).fetchone()[0]
    report = {
        "report": "audit", "config_id": config["config_id"],
        "label_funnel": dict(label_funnel), "comment_funnel": dict(comment_funnel),
        "label_eligible": label_statistics(list(users.values())),
        "neuroticism_direction": direction_check(list(users.values())),
        f"eligible_with_{minimum}_words": variants,
        "comments_matching_candidate_extra_patterns": candidates,
    }
    connection.close()
    _write_report(args.report_dir, "audit_report", report)
    return report


def code_version() -> str:
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = "unknown"
    return f"git {head}; pandora.py sha256 {file_sha256(Path(__file__))[:16]}"


def run_build(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    if not args.synthetic and not config["decisions_approved_by"]:
        raise BuildError("the team has not approved these decisions: fill decisions_approved_by in the config")
    salt = outside_git(args.salt_file, "the salt file").read_bytes().strip()
    manifest_dir = outside_git(args.manifest_dir, "the manifest directory")
    config, profiles, comments, users, label_funnel, connection, comment_funnel = _open(args)
    text, budget = config["text"], config["budget"]
    drop = (_FLAG_LIST if text["personality_subreddits_file"] else 0) | (_FLAG_LEAK if text["leak_regex_source"] else 0)
    extra = [re.compile(p) for p in text["extra_leak_patterns"]]
    shared = shared_texts(connection) if text["drop_texts_shared_between_users"] else frozenset()

    selected: dict[str, list] = {}
    filtered: Counter = Counter()
    too_little = 0
    outside_range: Counter = Counter()
    for author in users:
        kept = filtered_comments(connection, author, drop, extra, shared, filtered)
        if sum(c[1] for c in kept) < budget["min_usable_words"]:
            too_little += 1
            continue
        chosen = select_comments(kept, author, config["split"]["seed"], budget["words_per_user"],
                                 budget["overshoot_tolerance"])
        violation = range_violation(chosen, budget)
        if violation:
            outside_range[violation] += 1
            continue
        selected[author] = chosen
    connection.close()
    if not selected:
        raise BuildError("no user has enough usable text")

    cohort = {a: users[a] for a in selected}
    splits = assign_splits(cohort, config["split"])
    records = []
    for author in sorted(selected, key=lambda a: pseudonymize(a, salt)):
        records.append(BenchmarkRecord(pseudonymize(author, salt), splits[author],
                                       tuple(c[2] for c in selected[author]), cohort[author]["scores"]))
    parameters = {
        "words_per_user": budget["words_per_user"], "seed": config["split"]["seed"],
        "config_id": config["config_id"], "labels": config["labels"], "text": config["text"],
        "budget": budget,
    }
    write_manifest(
        manifest_dir, records, **config["manifest"],
        status="synthetic" if args.synthetic else "proposed",
        dataset={**config["dataset"], "sources": [
            {"name": p.name, "sha256": file_sha256(p)} for p in (profiles, comments)]},
        preprocessing={"protocol_version": config["config_id"], "parameters": parameters,
                       "code_version": code_version()},
        split={k: config["split"][k] for k in ("split_id", "method", "seed", "ratios")},
        score_min=config["labels"]["score_min"], score_max=config["labels"]["score_max"])
    manifest = load_manifest(manifest_dir)

    words = {a: sum(c[1] for c in s) for a, s in selected.items()}
    def crossing(key) -> int:
        owners: dict[Any, str] = {}
        return len({key(c) for author, chosen in selected.items() for c in chosen
                    if owners.setdefault(key(c), splits[author]) != splits[author]})

    report = {
        "report": "build", "config_id": config["config_id"], "status": manifest.status,
        "manifest_sha256": manifest.content_hash,
        "label_funnel": dict(label_funnel), "comment_funnel": dict(comment_funnel),
        "removed_from_label_eligible_users": dict(filtered),
        "users_without_enough_text": too_little,
        "users_outside_selected_word_range": {
            "total": sum(outside_range.values()),
            **{k: outside_range[k] for k in ("below_minimum", "above_maximum")}},
        "cohort": len(selected),
        "selected_words": _summary(list(words.values())),
        "users_below_target": cell(sum(w < budget["words_per_user"] for w in words.values())),
        "selected_comments_per_user": _summary([len(s) for s in selected.values()]),
        "comments_shared_across_splits": crossing(lambda c: c[2]),
        "near_duplicates_across_splits": crossing(lambda c: c[3]),
        "splits": {name: label_statistics([cohort[a] for a in selected if splits[a] == name]) for name in SPLITS},
    }
    _write_report(args.report_dir, "build_report", report)
    return report


def run_approve(args: argparse.Namespace) -> str:
    """Rewrite a reviewed proposed manifest as approved. Users and splits are unchanged."""
    proposed = load_manifest(args.manifest_dir, expected_hash=args.expected_hash)
    if proposed.status != "proposed":
        raise BuildError("only a proposed manifest can be approved")
    out = outside_git(args.out_dir, "the approved manifest directory")
    if (out / "manifest.json").exists():
        raise BuildError("the output directory already holds a manifest")
    header = proposed.header
    approved = write_manifest(
        out, proposed.records, manifest_id=header["manifest_id"], manifest_version=header["manifest_version"],
        status="approved", dataset=header["dataset"], preprocessing=header["preprocessing"],
        split=header["split"], score_min=header["targets"]["score_min"], score_max=header["targets"]["score_max"])
    (out / "approval.json").write_text(json.dumps(
        {"approved_by": args.approved_by, "proposed_sha256": args.expected_hash,
         "approved_sha256": approved.content_hash}, indent=2) + "\n", encoding="utf-8")
    return approved.content_hash


def _write_report(directory: str | Path, name: str, report: Mapping[str, Any]) -> None:
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python -m src.benchmark.pandora", description=__doc__.split("\n")[0])
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("audit", "build"):
        command = commands.add_parser(name)
        command.add_argument("--config", default=str(ROOT / "benchmark/configs/pandora_benchmark_proposed_v1.json"))
        command.add_argument("--profiles", default=str(ROOT / "data/pandora/author_profiles.csv"))
        command.add_argument("--comments", default=str(ROOT / "data/pandora/all_comments_since_2015.csv"))
        command.add_argument("--work-dir", required=True)
        command.add_argument("--report-dir", required=True)
        if name == "build":
            command.add_argument("--salt-file", required=True)
            command.add_argument("--manifest-dir", required=True)
            command.add_argument("--synthetic", action="store_true", help="for synthetic fixtures only")
    approve = commands.add_parser("approve")
    approve.add_argument("--manifest-dir", required=True)
    approve.add_argument("--expected-hash", required=True)
    approve.add_argument("--out-dir", required=True)
    approve.add_argument("--approved-by", action="append", required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "audit":
            run_audit(args)
        elif args.command == "build":
            run_build(args)
        else:
            print("approved manifest hash:", run_approve(args))
    except (BuildError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
