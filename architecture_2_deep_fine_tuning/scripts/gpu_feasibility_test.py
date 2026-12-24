#!/usr/bin/env python3
"""
TEMPORARY / DEV-ONLY: GPU feasibility test for 4-bit (NF4) LLM inference.

Not part of the benchmark. Uses a SYNTHETIC ~1,000-word prompt (no project data).
Run it manually on a GPU compute node, once per model:

    python scripts/gpu_feasibility_test.py --model Qwen/Qwen3-4B
    python scripts/gpu_feasibility_test.py --model Qwen/Qwen3-8B

Exit codes: 0 ok | 1 other error | 2 CUDA OOM | 3 no CUDA | 4 generation ran but
output is not valid JSON/schema | 5 model did not fit fully on the GPU (CPU/disk offload).
"""
import argparse
import gc
import json
import platform
import random
import re
import sys
import time
import traceback
from importlib import metadata

EXIT_OK, EXIT_ERROR, EXIT_OOM, EXIT_NO_CUDA, EXIT_BAD_JSON, EXIT_OFFLOAD = 0, 1, 2, 3, 4, 5
TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

# Synthetic, original, comment-like texts (only used to build a prompt of realistic length).
POOL = [
    "honestly i think the whole debate about remote work misses the point. some people thrive at home and some people need the office to stay sane, and companies that pretend there is one right answer are just making their lives harder than they need to be.",
    "I tried that recipe last weekend and it came out way too salty. maybe my stock was the issue, I used the cheap boxed one. next time I'll make the broth from scratch and see if it makes a difference, though it takes forever.",
    "Not sure why everyone is so angry about the update. The new layout is different, sure, but after about two days I stopped noticing. People really hate change even when the change is mostly harmless.",
    "I've been learning the guitar for about six months now and my fingers still hurt every single evening. My teacher says it gets better after the first year, which feels like a very long time to wait, but I keep going because the songs are fun.",
    "That movie was fine but it was not the masterpiece people keep saying it is. The second act dragged, the ending felt rushed, and the main character made decisions that did not make any sense for someone who was supposed to be so smart.",
    "If you are worried about the interview, just prepare three stories about projects you actually worked on and practice saying them out loud. Nobody expects a perfect answer, they just want to see how you think and whether you are pleasant to work with.",
    "We adopted a rescue dog last month and he is terrified of the vacuum cleaner, the doorbell, and for some reason the recycling bin. Progress is slow but yesterday he finally fell asleep on my feet, so I will count that as a win.",
    "Counterpoint: public transport is only good when it is frequent and reliable. Where I live the bus comes every forty minutes, so of course people drive. You cannot ask people to give up their cars without offering something actually better.",
    "I get that it's a popular opinion, but I disagree. Spending a lot on a phone every year is wasteful when the old one works perfectly. I would rather save the money and travel somewhere I have never been.",
    "My roommate keeps leaving dishes in the sink for days and when I bring it up she says she will do it later. We have had this exact conversation four times and I am running out of polite ways to say it.",
    "This is a really interesting question and I do not think there is a clean answer. Some studies suggest a small effect, others find nothing at all, and most of them have tiny samples, so I would be careful about drawing any strong conclusion.",
    "Just finished my last exam of the semester and I feel completely empty, like I should be celebrating but all I want is to sleep for two days. Anyone else get this weird crash after a stressful week ends?",
    "I always plan my week on Sunday night with a simple list. It takes ten minutes and saves me from the constant feeling that I am forgetting something. I know it sounds boring, but boring systems tend to work.",
    "lol I cannot believe the game is still bugged after three patches. I love it anyway but if they do not fix the matchmaking soon my whole friend group is going to drift to something else.",
    "Whenever I try to explain this concept to beginners I start with an everyday example, like sorting laundry, and only then introduce the formal definition. It is amazing how much faster people pick things up when they can picture it.",
    "Unpopular opinion maybe, but I think small talk is underrated. It is not about the weather, it is a way of saying I see you and I am not a threat. I used to hate it and now I kind of enjoy those thirty second chats.",
    "Thanks for the advice everyone. I ended up talking to my manager about the workload and she was much more understanding than I expected. We agreed to move one deadline and reassign a task, which already feels like a huge relief.",
    "The hike was beautiful but way harder than the description suggested. Two hours of steep climbing, no shade, and I forgot my hat. The view from the top made up for it though, and the cold lemonade afterwards tasted like heaven.",
    "I do not understand why people are so quick to assume bad intent online. Half the arguments I see come from someone misreading a short message. A little patience and one clarifying question would save so much drama.",
    "Has anyone tried the new coffee place near the station? I went yesterday and the espresso was great but the line took twenty minutes. I will probably go again but only on a day when I am not in a rush.",
    "My grandmother used to say that you learn more from a bad decision than a good one, and the older I get the more I think she was right. It does not make the bad decisions hurt any less in the moment though.",
    "I am trying to read more this year but every time I sit down my phone finds a way into my hand. Last week I left it in another room and finished sixty pages in one evening, so I guess the solution is obvious.",
    "Honestly the best career advice I ever got was to say yes to the boring projects nobody wanted. They taught me how the business actually works and when the interesting opportunities came up people already trusted me.",
    "Please do not take this the wrong way, but I think the plan has a few gaps. Who is responsible when the schedule slips, and what happens if the budget gets cut halfway through? It might be worth sorting that out before we commit.",
]


def log(msg=""):
    print(msg, flush=True)


def gb(x):
    return x / 1024 ** 3


def pkg_version(name):
    try:
        return metadata.version(name)
    except Exception:
        return "NOT INSTALLED"


def build_prompt(target_words, seed):
    rng = random.Random(seed)
    comments, total = [], 0
    while total < target_words:
        order = POOL[:]
        rng.shuffle(order)
        for c in order:
            comments.append(c)
            total += len(c.split())
            if total >= target_words:
                break
    body = "\n\n".join("Comment %d: %s" % (i + 1, c) for i, c in enumerate(comments))
    head = ("Below are %d Reddit comments written by the same person. Based only on their writing, "
            "estimate this person's Big Five personality traits as percentile scores from 0 to 100.\n\n" % len(comments))
    tail = ("\n\nRespond with ONLY a valid JSON object (no explanation, no markdown) with exactly these integer "
            'fields: {"openness": 0, "conscientiousness": 0, "extraversion": 0, "agreeableness": 0, "neuroticism": 0}')
    return head + body + tail, total, len(comments)


def parse_output(text):
    res = {"strict_json": False, "extracted_json": False, "schema_ok": False, "scores": None, "error": None}
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    obj = None
    try:
        obj = json.loads(s)
        res["strict_json"] = res["extracted_json"] = True
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                res["extracted_json"] = True
            except Exception as e:
                res["error"] = "%s: %s" % (type(e).__name__, e)
        else:
            res["error"] = "no JSON object found in output"
    if isinstance(obj, dict):
        ok = all(k in obj for k in TRAITS) and all(
            isinstance(obj[k], (int, float)) and not isinstance(obj[k], bool) and 0 <= obj[k] <= 100 for k in TRAITS)
        res["schema_ok"], res["scores"] = ok, obj
        if not ok and res["error"] is None:
            res["error"] = "JSON parsed but keys/values do not match the expected schema"
    elif res["error"] is None:
        res["error"] = "parsed JSON is not an object"
    return res


def is_oom(exc, torch):
    msg = str(exc).lower()
    return (isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg
            or "cublas_status_alloc_failed" in msg)


def device_used_gb(torch):
    free, total = torch.cuda.mem_get_info()
    return gb(total - free), gb(total)


def print_env(torch):
    log("=" * 70)
    log("ENVIRONMENT")
    log("=" * 70)
    log("python        : %s" % sys.version.replace("\n", " "))
    log("platform      : %s" % platform.platform())
    log("torch         : %s (built for CUDA %s)" % (torch.__version__, torch.version.cuda))
    for p in ("transformers", "accelerate", "bitsandbytes", "huggingface_hub", "tokenizers", "numpy"):
        log("%-14s : %s" % (p, pkg_version(p)))
    log("cuda available: %s" % torch.cuda.is_available())
    if not torch.cuda.is_available():
        return
    i = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info()
    log("gpu count     : %d" % torch.cuda.device_count())
    log("gpu name      : %s" % props.name)
    log("compute cap.  : %d.%d" % (props.major, props.minor))
    log("VRAM total    : %.2f GiB | free now: %.2f GiB" % (gb(total), gb(free)))
    log("torch arch list: %s" % torch.cuda.get_arch_list())
    try:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        bf16 = torch.cuda.is_bf16_supported()
    log("native bf16   : %s (this script uses float16 / float32 only)" % bf16)
    try:
        import bitsandbytes  # noqa: F401
        log("bitsandbytes import: OK")
    except Exception as e:
        log("bitsandbytes import: FAILED -> %s: %s" % (type(e).__name__, e))


def run(args, state, torch):
    state["stage"] = "environment check"
    print_env(torch)
    if not torch.cuda.is_available():
        log("\nERROR: CUDA is not available. Are you on the GPU node, inside the allocation?")
        return EXIT_NO_CUDA

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = getattr(torch, args.compute_dtype)
    summary = {"model": args.model, "compute_dtype": args.compute_dtype, "status": "started"}
    state["summary"] = summary

    # --- download / cache (timed separately so it does not pollute load time) ---
    state["stage"] = "downloading / locating model files"
    log("\n" + "=" * 70 + "\nMODEL FILES\n" + "=" * 70)
    t0 = time.perf_counter()
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=args.model)
    summary["download_or_cache_check_s"] = round(time.perf_counter() - t0, 1)
    log("download/cache check: %.1f s" % summary["download_or_cache_check_s"])

    # --- tokenizer + prompt ---
    state["stage"] = "loading tokenizer / building prompt"
    tok = AutoTokenizer.from_pretrained(args.model)
    state["tok"] = tok
    user_prompt, n_words, n_comments = build_prompt(args.words, args.seed)
    messages = [{"role": "user", "content": user_prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    thinking_off = text.rstrip().endswith("</think>")
    inputs = tok([text], return_tensors="pt")
    n_in = int(inputs["input_ids"].shape[-1])
    log("prompt: %d synthetic comments, %d words, %d tokens (incl. chat template)" % (n_comments, n_words, n_in))
    log("thinking disabled via chat template (empty <think> block present): %s" % thinking_off)
    summary.update(prompt_words=n_words, prompt_tokens=n_in, thinking_disabled=thinking_off)

    # --- model load (NF4, 4-bit) ---
    state["stage"] = "loading model (4-bit NF4)"
    log("\n" + "=" * 70 + "\nLOADING %s (NF4, compute dtype %s, device_map=auto)\n" % (args.model, args.compute_dtype) + "=" * 70)
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb_cfg, device_map="auto", torch_dtype=torch.float16)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    state["model"] = model
    model.eval()
    dev_map = getattr(model, "hf_device_map", None) or {}
    devices = sorted(set(str(v) for v in dev_map.values()))
    used, total = device_used_gb(torch)
    summary.update(load_time_s=round(load_s, 1), model_footprint_gib=round(gb(model.get_memory_footprint()), 2),
                   after_load_allocated_gib=round(gb(torch.cuda.memory_allocated()), 2),
                   peak_during_load_allocated_gib=round(gb(torch.cuda.max_memory_allocated()), 2),
                   device_used_after_load_gib=round(used, 2), devices=devices)
    log("model load time          : %.1f s" % load_s)
    log("model memory footprint   : %.2f GiB" % summary["model_footprint_gib"])
    log("torch allocated after load: %.2f GiB | peak during load: %.2f GiB" % (
        summary["after_load_allocated_gib"], summary["peak_during_load_allocated_gib"]))
    log("device memory in use (incl. CUDA context): %.2f / %.2f GiB" % (used, total))
    log("devices used by model    : %s" % devices)
    if any(d in ("cpu", "disk") for d in devices):
        log("\nERROR: part of the model was offloaded to CPU/disk. The model does NOT fit on the GPU; "
            "timings would not be representative.")
        summary["status"] = "offloaded"
        return EXIT_OFFLOAD

    # --- deterministic generation ---
    gc_ = model.generation_config
    gc_.do_sample, gc_.temperature, gc_.top_p, gc_.top_k = False, None, None, None
    inputs = inputs.to(model.device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    results = []
    for r in range(1, args.runs + 1):
        state["stage"] = "generation (run %d)" % r
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=pad_id)
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t0
        new_ids = out[0, n_in:]
        n_out = int(new_ids.shape[-1])
        gen_text = tok.decode(new_ids, skip_special_tokens=True)
        used, total = device_used_gb(torch)
        results.append(dict(run=r, gen_time_s=round(gen_s, 2), new_tokens=n_out,
                            tokens_per_s=round(n_out / gen_s, 2) if gen_s > 0 else None,
                            peak_allocated_gib=round(gb(torch.cuda.max_memory_allocated()), 2),
                            peak_reserved_gib=round(gb(torch.cuda.max_memory_reserved()), 2),
                            device_used_gib=round(used, 2)))
        log("\n" + "=" * 70 + "\nGENERATION RUN %d%s\n" % (r, " (includes CUDA warm-up)" if r == 1 else "") + "=" * 70)
        log("generation time : %.2f s | new tokens: %d | %.2f tok/s" % (gen_s, n_out, n_out / gen_s if gen_s else 0))
        log("peak allocated  : %.2f GiB | peak reserved: %.2f GiB | device in use: %.2f / %.2f GiB" % (
            results[-1]["peak_allocated_gib"], results[-1]["peak_reserved_gib"], used, total))
        log("--- generated output ---\n%s\n------------------------" % gen_text)
        if gen_text.strip() and set(gen_text.strip()) <= set("!"):
            log("WARNING: output is only '!' characters -> likely fp16 overflow/NaN. Retry with --compute-dtype float32.")
        parsed = parse_output(gen_text)
    summary.update(runs=results, strict_json=parsed["strict_json"], extracted_json=parsed["extracted_json"],
                   schema_ok=parsed["schema_ok"], parsed_scores=parsed["scores"], parse_error=parsed["error"])

    log("\n" + "=" * 70 + "\nJSON CHECK (last run)\n" + "=" * 70)
    log("raw output is valid JSON : %s" % parsed["strict_json"])
    log("JSON extractable         : %s" % parsed["extracted_json"])
    log("schema OK (5 traits, 0-100): %s" % parsed["schema_ok"])
    log("parsed scores            : %s" % parsed["scores"])
    if parsed["error"]:
        log("parse note               : %s" % parsed["error"])
    summary["status"] = "ok" if parsed["schema_ok"] else "bad_json"
    return EXIT_OK if parsed["schema_ok"] else EXIT_BAD_JSON


def cleanup(state, torch):
    for k in list(state.keys()):
        if k in ("model", "tok"):
            del state[k]
    gc.collect()
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        log("\n[cleanup] torch allocated: %.2f GiB | reserved: %.2f GiB (process exit frees the rest)" % (
            gb(torch.cuda.memory_allocated()), gb(torch.cuda.memory_reserved())))
    except Exception as e:  # never fail inside cleanup
        log("[cleanup] note: %s: %s" % (type(e).__name__, e))


def main():
    ap = argparse.ArgumentParser(description="Temporary GPU feasibility test (NF4 4-bit, Hugging Face).")
    ap.add_argument("--model", required=True, help="e.g. Qwen/Qwen3-4B or Qwen/Qwen3-8B")
    ap.add_argument("--words", type=int, default=1000, help="approx. words in the synthetic prompt (default 1000)")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--runs", type=int, default=1, help="number of generations (run 1 includes warm-up)")
    ap.add_argument("--compute-dtype", choices=["float16", "float32"], default="float16",
                    help="bnb 4-bit compute dtype (bf16 intentionally not offered: GTX 1080 Ti has no native bf16)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        import torch
    except Exception as e:
        log("ERROR: cannot import torch (%s: %s). Is the venv activated?" % (type(e).__name__, e))
        return EXIT_ERROR

    state, code = {"stage": "start"}, EXIT_ERROR
    try:
        code = run(args, state, torch)
    except BaseException as e:  # noqa: BLE001 - we want to report everything and still clean up
        if isinstance(e, KeyboardInterrupt):
            log("\nInterrupted by user.")
        elif is_oom(e, torch):
            code = EXIT_OOM
            log("\n" + "!" * 70)
            log("CUDA OUT OF MEMORY during stage: %s" % state.get("stage"))
            log("The model/prompt does not fit in this GPU's VRAM with the current settings.")
            try:
                log("torch peak allocated: %.2f GiB | peak reserved: %.2f GiB" % (
                    gb(torch.cuda.max_memory_allocated()), gb(torch.cuda.max_memory_reserved())))
            except Exception:
                pass
            log("First line of the error: %s" % str(e).strip().splitlines()[0][:300])
            log("!" * 70)
        else:
            log("\nERROR during stage '%s': %s: %s" % (state.get("stage"), type(e).__name__, e))
            traceback.print_exc()
    finally:
        s = state.get("summary")
        if s is not None and s.get("status") in ("started", None):
            s["status"] = "oom" if code == EXIT_OOM else "error"
        cleanup(state, torch)
        if s is not None:
            log("SUMMARY_JSON: " + json.dumps(s))
        log("exit code: %d" % code)
    return code


if __name__ == "__main__":
    sys.exit(main())
