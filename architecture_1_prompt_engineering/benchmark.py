"""Adapter to TraitScope's approved, immutable shared benchmark manifest."""
from common import *
from shared_benchmark.contract import load_manifest


class Benchmark:
    def __init__(self, path, approved):
        self.path = Path(path)
        manifest = load_manifest(self.path, expected_hash=approved, require_approved=True)
        self.hash = manifest.content_hash
        self.version = manifest.header['manifest_version']
        check(manifest.header['targets']['order'] == list(T), 'trait order')
        check(manifest.header['targets']['score_min'] == 0 and
              manifest.header['targets']['score_max'] == 100, 'score range')
        check(all(r.segments and r.targets is not None for r in manifest.records),
              'missing segments or targets in approved manifest')
        self.rows = {r.user_key: r for r in manifest.records}

    def ids(self, split):
        check(split in ('train', 'validation', 'test'), 'unknown split')
        return [uid for uid, record in self.rows.items() if record.split == split]

    def texts(self, ids):
        ids = list(ids)
        check(len(ids) == len(set(ids)) and all(uid in self.rows for uid in ids),
              'duplicate or unknown user in requested roster')
        return {uid: list(self.rows[uid].segments) for uid in ids}

    def labels(self, split):
        return {uid: scores(dict(zip(T, self.rows[uid].targets))) for uid in self.ids(split)}
