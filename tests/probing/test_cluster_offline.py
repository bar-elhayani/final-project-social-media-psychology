"""Software-only check of pinned model and offline loading, with no real GPU."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from src.probing.extract import FrozenQwen
from src.probing.util import yaml_config


def test_bar_offline_pinned_model_and_tokenizer(monkeypatch):
    cfg=yaml_config(Path("configs/probing/extract_qwen4b.yaml"))
    pin="1cfa9a7208912126459214e8b04321603b3df60c"
    assert cfg["model_id"]=="Qwen/Qwen3-4B"
    assert cfg["model_revision"]==cfg["tokenizer_revision"]==pin
    calls=[]
    def record(name,result):
        def load(model_id,**kw):
            calls.append((name,model_id,kw)); return result
        return load
    cuda=NS(is_available=lambda: True,manual_seed_all=lambda seed: None)
    fake_torch=NS(cuda=cuda,manual_seed=lambda seed: None,
        use_deterministic_algorithms=lambda *a,**k: None,float16="fp16",float32="fp32")
    model=NS()
    model.eval=lambda: model; model.requires_grad_=lambda frozen: model
    model.get_input_embeddings=lambda: NS(weight=NS(device="fixture_gpu"))
    fake_transformers=NS(
        AutoTokenizer=NS(from_pretrained=record("tokenizer",NS(pad_token_id=0,eos_token_id=1))),
        AutoConfig=NS(from_pretrained=record("config",NS(hidden_size=2560,num_hidden_layers=36,model_type="qwen3"))),
        AutoModel=NS(from_pretrained=record("model",model)),
        BitsAndBytesConfig=lambda **kw: kw)
    monkeypatch.setitem(sys.modules,"torch",fake_torch)
    monkeypatch.setitem(sys.modules,"transformers",fake_transformers)
    FrozenQwen(cfg)
    assert [name for name,_,_ in calls]==["tokenizer","config","model"]
    for _,model_id,kw in calls:
        assert model_id==cfg["model_id"] and kw["revision"]==pin
        assert kw["local_files_only"] is True and kw["trust_remote_code"] is False
