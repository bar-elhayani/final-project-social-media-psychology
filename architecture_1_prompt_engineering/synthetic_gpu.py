"""Optional GPU preflight on fictional text. No filesystem access to benchmark data."""
from run import *
from sensitivity import stability

if __name__=='__main__':
    print(diagnostics())
    gpu=GPU()
    sample=['I plan my week in a notebook every Sunday.',
            'During holidays I sometimes abandon my schedule and improvise.',
            'I took my neighbor shopping when she broke her leg.',
            'I enjoy trying unfamiliar recipes and hosting large dinners.']
    with tempfile.TemporaryDirectory() as d:
        _,s=execute({'fiction':sample},Path(d),gpu,'v1','synthetic','train')
        print('SYNTHETIC ONLY',s)
        print('STABILITY',stability(gpu,sample))
