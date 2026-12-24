"""Create a source-only release and notebook. No private directories are traversed."""
import ast, base64, hashlib, io, json, os, zipfile
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
names=('bar_data batching q_audit synthetic_matrix benchmark common evaluate experiment figures gpu pipeline run sensitivity synthetic_gpu').split()
allowed=[n+'.py' for n in names]+['requirements.txt','.gitignore','configs/base.json','configs/ipip50.json',
    'scripts/gpu.sh','scripts/bar.sbatch','scripts/job.sbatch','scripts/key.py','scripts/package.py',
    'tests/test_cluster.py','tests/test_q_audit.py','tests/test_system.py','tests/test_workflow.py','tests/test_diagnostics.py']
allowed+=['prompts/'+k+'.txt' for k in 'D E P Q full preserve repair system v1 v2 v3'.split()]

def archive(files):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name in files:
            z.writestr(zipfile.ZipInfo(name),Path(name).read_bytes().replace(b'\r\n',b'\n'),compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()

cells=[]
def cell(source,kind='code'):
    v=dict(cell_type=kind,metadata={},source=source.strip().splitlines(True),id='traits-'+str(len(cells)))
    if kind=='code':
        ast.parse(source.strip())
        v.update(outputs=[],execution_count=None)
    cells.append(v)
def note(s):
    cell(s,'markdown')

payload=archive(allowed)
note("""# TraitScope · Architecture 1
Source-only notebook. Use a free, approved GPU runtime. No private dataset is included. Run sections individually. No payment, Drive mount, private inference or full run is enabled by default. Do not paste personal data into cells. Runtime resets require rerunning setup. A persistent private checkpoint directory is mandatory for research runs.""")
cell("""import os, sys, subprocess, hashlib, base64, io, zipfile, json
from pathlib import Path
root=Path('/content/traits_a1')
root.mkdir(exist_ok=True)
os.chdir(root)
blob=base64.b64decode('"""+base64.b64encode(payload).decode()+"""')
assert hashlib.sha256(blob).hexdigest()=='"""+hashlib.sha256(payload).hexdigest()+"""'
zipfile.ZipFile(io.BytesIO(blob)).extractall(root)
assert (3,10)<=sys.version_info[:2]<=(3,12), 'Select Python 3.10–3.12'
def command(*args):
    subprocess.run(args,check=True,cwd=root)
command('nvidia-smi')
command(sys.executable,'-m','pip','install','virtualenv')
command(sys.executable,'-m','virtualenv','/content/traits-env')
py='/content/traits-env/bin/python'
os.environ['PATH']='/content/traits-env/bin:'+os.environ['PATH']
command(py,'-m','pip','install','torch==2.7.1','--index-url','https://download.pytorch.org/whl/cu126')
command(py,'-m','pip','install','-r','requirements.txt')
command(py,'-m','pip','check')
command(py,'-m','unittest','discover','-s','tests','-v')
def phase(*args):
    command('bash','scripts/gpu.sh',*args)
phase('hardware')""")
note("""## Public model only
Enable on a free GPU allocation. The model is downloaded once per fresh runtime. No research data is used. The separate synthetic preflight loads Qwen, exercises all paths and attempts 20 uncached identical calls.""")
cell("""FREE_GPU_CONFIRMED=False
if FREE_GPU_CONFIRMED:
    command(py,'-c',"from common import CFG; from huggingface_hub import snapshot_download; snapshot_download(CFG['model'],revision=CFG['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])")
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    command(py,'synthetic_gpu.py')""")
note("""## Approved private storage only
Stop unless the data owner explicitly approves both Colab and the chosen persistent storage. Set PRIVATE_ROOT to an existing restricted directory outside the source tree containing benchmark/. Mount Drive only if separately authorized. Use the team-approved digest and failure policy. One writer only. Never share a notebook containing private output. Re-run a phase after interruption with identical settings.""")
cell("""DATA_AUTHORIZED=False
CONTRACT_CHECKED=False
MOUNT_APPROVED_DRIVE=False
PRIVATE_ROOT=''
TEAM_DIGEST=''
POLICY='' # mean or paired_complete, only if approved
if DATA_AUTHORIZED and CONTRACT_CHECKED and FREE_GPU_CONFIRMED:
    if MOUNT_APPROVED_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive')
    assert PRIVATE_ROOT and Path(PRIVATE_ROOT).is_absolute() and Path(PRIVATE_ROOT,'benchmark').is_dir()
    assert POLICY in ['mean','paired_complete'] and len(TEAM_DIGEST)==64
    os.environ.update(A1_PRIVATE=PRIVATE_ROOT,A1_DIGEST=TEAM_DIGEST,A1_POLICY=POLICY,A1_CONTRACT_REVIEWED='yes')
    run_dir=Path(PRIVATE_ROOT)/'runs'/TEAM_DIGEST
    if not (run_dir/'frozen.json').exists():
        phase('check')
        phase('smoke')
    print(json.loads((run_dir/'smoke/repeat.json').read_text())['stable'])""")
note('## Train pilot · inspect smoke diagnostics first')
cell("""SMOKE_REVIEWED=False
if SMOKE_REVIEWED and DATA_AUTHORIZED and CONTRACT_CHECKED and FREE_GPU_CONFIRMED and not (run_dir/'frozen.json').exists():
    phase('pilot')
    print((run_dir/'pilot/pilot_he.md').read_text())""")
note('## Stop for explicit full-run approval after measured estimates. Validation sensitivity and freeze')
cell("""FULL_RUN_APPROVED=False
if FULL_RUN_APPROVED and SMOKE_REVIEWED and DATA_AUTHORIZED and CONTRACT_CHECKED and FREE_GPU_CONFIRMED:
    versions=json.loads((root/'configs/base.json').read_text())['stage_versions']
    if not (run_dir/'frozen.json').exists():
        phase('validation','--approved')
        for stage in 'EPDQ':
            for i in range(2,versions[stage]+1):
                phase('validation','--version',stage+str(i),'--approved')
        phase('freeze','--approved')""")
note('## Locked Test · run only after the three team locks')
cell("""ALL_THREE_LOCKED=False
if ALL_THREE_LOCKED and FULL_RUN_APPROVED and DATA_AUTHORIZED and CONTRACT_CHECKED and FREE_GPU_CONFIRMED:
    for task in ('test','evaluate','report'):
        phase(task,'--approved','--team-locked')""")
nb=dict(cells=cells,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=5)
Path('scripts/colab.ipynb').write_bytes(json.dumps(nb,indent=1).encode('utf8'))
release=archive(allowed+['scripts/colab.ipynb','README.md','reports/methods.md','reports/status_he.md'])
assert zipfile.ZipFile(io.BytesIO(release)).testzip() is None
Path('../TraitScope-A1.zip').write_bytes(release)
print(len(allowed),len(release),hashlib.sha256(release).hexdigest())
