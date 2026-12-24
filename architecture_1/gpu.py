import time
from common import *

def diagnostics():
    import platform, shutil, psutil, torch
    info=dict(os=platform.platform(),cpu=platform.processor(),cores=os.cpu_count(),
              available_ram=psutil.virtual_memory().available,disk_free=shutil.disk_usage('.').free,
              torch=torch.__version__,cuda=torch.version.cuda,available=torch.cuda.is_available())
    if info['available']:
        info.update(gpu=torch.cuda.get_device_name(),vram=torch.cuda.get_device_properties(0).total_memory,
                    capability=torch.cuda.get_device_capability(),compiled=torch.cuda.get_arch_list())
    return info

class GPU:
    def __init__(self):
        import torch, transformers as hf
        self.t=torch
        check(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (6,0),'compatible CUDA required')
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True,warn_only=True)
        torch.backends.cuda.matmul.allow_tf32=False
        kwargs=dict(revision=CFG['revision'],local_files_only=True,trust_remote_code=False)
        self.tok=hf.AutoTokenizer.from_pretrained(CFG['model'],**kwargs)
        quant=hf.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
        self.net=hf.AutoModelForCausalLM.from_pretrained(CFG['model'],device_map={'':0},torch_dtype=torch.float16,
                  quantization_config=quant,attn_implementation='sdpa',**kwargs).eval()
        self.net.requires_grad_(False)
        check(self.net.is_loaded_in_4bit and all(p.is_cuda for p in self.net.parameters()))

    def __call__(self,messages,limit):
        t=self.t
        ids=self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                         enable_thinking=False,return_tensors='pt')
        n=ids.shape[1]
        check(n+limit<=min(32768,self.net.config.max_position_embeddings),'context overflow')
        t.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        try:
            with t.inference_mode():
                ids=ids.cuda()
                y=self.net.generate(ids,attention_mask=t.ones_like(ids),max_new_tokens=limit,do_sample=False,
                        num_beams=1,pad_token_id=self.tok.eos_token_id,use_cache=True)[0,n:].tolist()
        except t.cuda.OutOfMemoryError:
            t.cuda.empty_cache()
            raise RuntimeError('OOM') from None
        return dict(raw=self.tok.decode(y,skip_special_tokens=True),seconds=time.perf_counter()-start,
            input_tokens=n,output_tokens=len(y),at_limit=len(y)==limit,vram=t.cuda.max_memory_allocated())

    def batch(self, requests):
        if len(requests)==1:
            return [self(*requests[0])]
        t=self.t
        start=time.perf_counter()
        limit=requests[0][1]
        check(all(n==limit for _,n in requests))
        ids=[self.tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True,
                enable_thinking=False) for m,_ in requests]
        width=max(map(len,ids))
        check(width+limit<=min(32768,self.net.config.max_position_embeddings),'context overflow')
        pad=self.tok.eos_token_id
        t.cuda.reset_peak_memory_stats()
        with t.inference_mode():
            batch=t.tensor([[pad]*(width-len(x))+x for x in ids],device='cuda')
            mask=t.tensor([[0]*(width-len(x))+[1]*len(x) for x in ids],device='cuda')
            out=self.net.generate(batch,attention_mask=mask,max_new_tokens=limit,
                do_sample=False,num_beams=1,pad_token_id=pad,use_cache=True)[:,width:].tolist()
        stop=self.net.generation_config.eos_token_id
        stops=set(stop if isinstance(stop,list) else [stop])
        results=[]
        for x,y in zip(ids,out,strict=True):
            n=next((j+1 for j,v in enumerate(y) if v in stops),len(y))
            results.append(dict(raw=self.tok.decode(y[:n],skip_special_tokens=True),
                input_tokens=len(x),output_tokens=n,vram=t.cuda.max_memory_allocated(),
                batch_size=len(out),at_limit=n==limit))
        elapsed=time.perf_counter()-start
        for r in results:
            r.update(seconds=elapsed/len(results),batch_seconds=elapsed)
        return results
