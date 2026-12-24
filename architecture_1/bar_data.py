"""Read Bar's approved release in place with his own validator."""
import sys
from common import ROOT, os, Path, T, scores, check, sha

class Shared:
    def __init__(self):
        repo=Path(os.environ.get('BAR_REPO',ROOT.parent)).expanduser().resolve()
        module=repo/'src/benchmark/contract.py'
        check(module.is_file(),'Set BAR_REPO to the checkout of bar containing src/benchmark/contract.py')
        sys.path.insert(0,str(repo))
        from src.benchmark import contract
        check(Path(contract.__file__).resolve()==module,'Wrong contract loaded')
        path=Path(os.environ.get('ARCH2_MANIFEST_DIR','~/traitscope/manifest/approved')).expanduser()
        expected=os.environ['ARCH2_MANIFEST_HASH']
        manifest=contract.load_manifest(path, expected_hash=expected,require_approved=True)
        self.hash=manifest.content_hash
        check(self.hash==expected,'manifest mismatch')
        header=manifest.header
        t=header['targets']
        check(list(t['order'])==list(T) and (t['score_min'],t['score_max'])==(0,100),'OCEAN scale')
        self.version=dict(release=header['manifest_version'],contract=sha(module))
        self.groups={s:manifest.split_records(s) for s in ('train','validation','test')}
        self.rows={r.user_key:r for group in self.groups.values() for r in group}
        check(len(self.rows)==sum(map(len,self.groups.values())) and all(self.groups.values()),'roster')
        check(all(r.segments and r.targets is not None for r in self.rows.values()),'Incomplete records. Resolve exclusions with Bar.')
    def ids(self,s):
        return [r.user_key for r in self.groups[s]]
    def texts(self,ids):
        return {k:list(self.rows[k].segments) for k in ids}
    def labels(self,s):
        return {r.user_key:scores(dict(zip(T,r.targets,strict=True))) for r in self.groups[s]}
