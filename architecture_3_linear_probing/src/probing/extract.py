"""Lazy Qwen adapter; no network/model load until gated real command."""
from __future__ import annotations
import random
import re
import time
import numpy as np
from .pool import *
from .util import *

def validate_config(cfg):
    require(tuple(cfg["layers"])==LAYERS and cfg["hidden_size"]==2560 and cfg["num_hidden_layers"]==36,"Unexpected primary architecture")
    for item in ("model_revision","tokenizer_revision"):
        require(isinstance(cfg.get(item),str) and re.fullmatch(r"[0-9a-f]{40}",cfg[item]),"Immutable team-approved model/tokenizer commit required")
    require(cfg["chunk_tokens"]==512 and cfg["batch_size"]>=1 and cfg["precision"] in ("nf4","fp16","fp32"),"Invalid primary extraction config")
    require(isinstance(cfg.get("author_batch_size",1),int) and 1<=cfg.get("author_batch_size",1)<=32,"Invalid author batch size")

class FrozenQwen:
    def __init__(self,cfg, *, random_weights=False):
        validate_config(cfg)
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig
        self.torch=torch; self.cfg=cfg
        random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg["seed"])
        torch.use_deterministic_algorithms(True,warn_only=True)
        # Match the BGU cluster's offline artifact workflow; cache immutable
        # revisions before scheduling. Never attempt a model download in a job.
        self.tokenizer=AutoTokenizer.from_pretrained(cfg["model_id"],revision=cfg["tokenizer_revision"],trust_remote_code=False,local_files_only=True)
        config=AutoConfig.from_pretrained(cfg["model_id"],revision=cfg["model_revision"],trust_remote_code=False,local_files_only=True)
        require(config.hidden_size==2560 and config.num_hidden_layers==36,"Qwen config mismatch")
        require(config.model_type=="qwen3","Not Qwen3 architecture")
        dtype={"nf4":getattr(torch,cfg["compute_dtype"]),"fp16":torch.float16,"fp32":torch.float32}[cfg["precision"]]
        if cfg["precision"] in ("nf4","fp16"): require(torch.cuda.is_available(),"CUDA required for configured precision")
        kw={"torch_dtype":dtype,"attn_implementation":cfg["attention"],"trust_remote_code":False}
        if random_weights:
            require(cfg["precision"]!="nf4","Random-weight model requires explicit fp16/fp32 precision; no fake NF4 equivalence")
            self.model=AutoModel.from_config(config,**kw)
            if torch.cuda.is_available(): self.model.to("cuda")
        else:
            if cfg["precision"]=="nf4":
                kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=cfg["double_quant"])
            self.model=AutoModel.from_pretrained(cfg["model_id"],revision=cfg["model_revision"],device_map="auto" if torch.cuda.is_available() else None,local_files_only=True,**kw)
        self.model.eval().requires_grad_(False)
        self.device=self.model.get_input_embeddings().weight.device
        self.pad_id=self.tokenizer.pad_token_id
        if self.pad_id is None: self.pad_id=self.tokenizer.eos_token_id
        require(self.pad_id is not None,"Tokenizer missing pad/eos ID")
    def tokenize(self,comments):
        # No inserted BOS/EOS or ChatML. Delimiters are included content tokens.
        return self.tokenizer.encode(self.cfg["delimiter"].join(comments),add_special_tokens=False,truncation=False)
    def forward(self,batch):
        t=self.torch
        ids,mask=pad(batch,self.pad_id)
        with t.inference_mode():
            x=t.as_tensor(ids,device=self.device); m=t.as_tensor(mask,device=self.device)
            out=self.model(input_ids=x,attention_mask=m,output_hidden_states=True,use_cache=False,return_dict=True)
            require(len(out.hidden_states)==37,"Unexpected hidden-state tuple")
            require(t.equal(out.last_hidden_state,out.hidden_states[-1]),"Final hidden-state tuple does not match last_hidden_state")
            features=[]
            for idx in self.cfg["layers"]:
                h=out.hidden_states[idx].float()
                require(h.shape[-1]==2560 and h.shape[:2]==m.shape,"Unexpected hidden shape")
                mask_on=m.to(h.device).bool()
                pooled=t.where(mask_on.unsqueeze(-1),h,0).sum(dim=1)/mask_on.sum(dim=1,keepdim=True)
                features.append(pooled.cpu().numpy())
        return np.stack(features,axis=1),mask.sum(axis=1)
    def extract(self,comments):
        t=self.torch; start=time.perf_counter()
        if t.cuda.is_available(): t.cuda.reset_peak_memory_stats()
        ids=self.tokenize(comments); seq=chunks(ids,self.cfg["chunk_tokens"])
        size=self.cfg["batch_size"]; i=0; vectors=[]; weights=[]; retries=0
        while i<len(seq):
            try:
                a,w=self.forward(seq[i:i+size]); vectors.extend(a); weights.extend(w); i+=len(a)
            except t.cuda.OutOfMemoryError:
                if size==1: raise
                retries+=1; size=max(1,size//2); t.cuda.empty_cache()
        require(sum(weights)==len(ids),"Token coverage incomplete")
        result=aggregate(vectors,weights)
        telemetry={"token_coverage":1.0,"tokens":len(ids),"chunks":len(seq),"runtime_s":time.perf_counter()-start,"batch_size":size,"oom_retries":retries,"peak_allocated_bytes":int(t.cuda.max_memory_allocated()) if t.cuda.is_available() else 0,"peak_reserved_bytes":int(t.cuda.max_memory_reserved()) if t.cuda.is_available() else 0}
        return result,telemetry

    def extract_many(self,authors):
        """Batch independent chunks from multiple authors, not their text.

        Each author retains their exact original tokenizer sequence, chunk
        boundaries, masks, weights and independent user-level aggregation.
        One author never attends to another author. Fall back to smaller GPU
        batches on OOM; the real smoke checks group vs individual outputs.
        """
        require(bool(authors),"Empty author batch")
        t=self.torch; start=time.perf_counter()
        if t.cuda.is_available(): t.cuda.reset_peak_memory_stats()
        ids=[self.tokenize(c) for c in authors]
        seqs=[chunks(x,self.cfg["chunk_tokens"]) for x in ids]
        seq=[c for group in seqs for c in group]
        owners=[i for i,group in enumerate(seqs) for _ in group]
        vectors=[[] for _ in authors]; weights=[[] for _ in authors]
        size=self.cfg["batch_size"]; pos=0; retries=0
        while pos<len(seq):
            try:
                a,w=self.forward(seq[pos:pos+size])
                require(len(a)==len(w)==min(size,len(seq)-pos),"Chunk batch length mismatch")
                for j,(v,n) in enumerate(zip(a,w)):
                    i=owners[pos+j]; vectors[i].append(v); weights[i].append(n)
                pos+=len(a)
            except t.cuda.OutOfMemoryError:
                if size==1: raise
                retries+=1; size=max(1,size//2); t.cuda.empty_cache()
        elapsed=time.perf_counter()-start
        peak=int(t.cuda.max_memory_allocated()) if t.cuda.is_available() else 0
        reserved=int(t.cuda.max_memory_reserved()) if t.cuda.is_available() else 0
        results=[]
        for i in range(len(authors)):
            require(sum(weights[i])==len(ids[i]),"Token coverage incomplete")
            results.append((aggregate(vectors[i],weights[i]),{"token_coverage":1.0,"tokens":len(ids[i]),"chunks":len(seqs[i]),"runtime_s":elapsed*len(seqs[i])/len(seq),"batch_size":size,"oom_retries":retries,"peak_allocated_bytes":peak,"peak_reserved_bytes":reserved,"authors_in_batch":len(authors)}))
        return results

def extract_split(model,store,meta,texts,shard=0,shards=1):
    require(0<=shard<shards and len(meta)==len(texts),"Invalid shard")
    failures=0
    group_size=model.cfg.get("author_batch_size",1)
    pending=[i for i in range(shard,len(meta),shards) if store.get(meta[i]) is None]
    for start in range(0,len(pending),group_size):
        indices=pending[start:start+group_size]
        if len(indices)>1:
            try:
                result=model.extract_many([texts[i] for i in indices])
                require(len(result)==len(indices),"Author batch length mismatch")
                for i,(a,t) in zip(indices,result): store.put(meta[i],a,t)
                continue
            except (model.torch.cuda.OutOfMemoryError,ContractError):
                # Isolate a bad author or memory pressure without losing the
                # other authors' progress. No automatic sample deletion.
                model.torch.cuda.empty_cache()
        for i in indices:
            if store.get(meta[i]) is not None: continue
            try:
                a,t=model.extract(texts[i]); store.put(meta[i],a,t)
            except (model.torch.cuda.OutOfMemoryError,ContractError):
                failures+=1
    return failures

def real_smoke(model,texts):
    require(len(texts)>=10,"Ten real training authors required")
    telemetry=[]; reference=[]
    batch=chunks(model.tokenize(texts[0]),model.cfg["chunk_tokens"])
    # A multi-chunk equivalence check is relevant only when the approved execution uses batching.
    chunk_batching=model.cfg["batch_size"]>1
    if len(batch)>1 and chunk_batching:
        a,_=model.forward(batch[:2])
        b=np.concatenate([model.forward([chunk])[0] for chunk in batch[:2]],axis=0)
        require(np.allclose(a,b,rtol=model.cfg["repeat_rtol"],atol=model.cfg["repeat_atol"]),"Batch vs individual smoke failed")
    for text in texts[:10]:
        a,t=model.extract(text); b,_=model.extract(text)
        require(a.shape==(6,2560) and np.isfinite(a).all() and np.allclose(a,b,rtol=model.cfg["repeat_rtol"],atol=model.cfg["repeat_atol"]),"Real smoke repeatability/shape failed")
        telemetry.append(t); reference.append(a)
    grouped=[]; group_size=model.cfg.get("author_batch_size",1)
    if group_size>1:
        for start in range(0,10,group_size):
            grouped.extend(model.extract_many(texts[start:min(start+group_size,10)]))
        require(len(grouped)==len(reference),"Cross-author smoke coverage mismatch")
        for a,(b,t) in zip(reference,grouped):
            require(np.allclose(a,b,rtol=model.cfg["repeat_rtol"],atol=model.cfg["repeat_atol"]),"Cross-author batch vs individual smoke failed")
        telemetry.extend(t for _,t in grouped)
    mean=float(np.mean([t["runtime_s"] for t in telemetry[:10]]))
    batched_mean=float(sum(t["runtime_s"] for _,t in grouped)/10) if grouped else mean
    return {"authors":10,"mean_seconds":mean,"batched_mean_seconds":batched_mean,"author_batch_size":group_size,"chunk_batch_size":model.cfg["batch_size"],"chunk_batch_equivalence_checked":bool(len(batch)>1 and chunk_batching),"cross_author_equivalence_checked":bool(grouped),"execution_mode":"serial_chunks" if not chunk_batching and group_size==1 else "batched","peak_allocated_bytes":max(t["peak_allocated_bytes"] for t in telemetry),"peak_reserved_bytes":max(t["peak_reserved_bytes"] for t in telemetry),"token_coverage":1.0}
