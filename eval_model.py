"""Compare base vs fine-tuned model on the held-out eval windows.

Metrics:
  * eval loss on assistant tokens (lower = better fit to held-out trajectories)
  * next-action test: prompt with everything up to an assistant turn, greedy
    generate, then check the output parses as tool calls and whether the
    tool name matches what the real agent did.
      strict  = proper <tool_call>...</tool_call> tags (the format being taught)
      lenient = any JSON {"name", "arguments"} object, tagged or not

    python eval_model.py --models Qwen/Qwen2.5-Coder-1.5B-Instruct /path/to/final
"""

import argparse
import glob
import json
import os
import random
import re

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def load_rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def spans(labels):
    out, cur = [], None
    for i, l in enumerate(labels):
        if l != -100 and cur is None:
            cur = i
        if l == -100 and cur is not None:
            out.append((cur, i))
            cur = None
    if cur is not None:
        out.append((cur, len(labels)))
    return out


def parse_calls(text):
    calls = []
    for blob in CALL_RE.findall(text):
        try:
            obj = json.loads(blob)
            ok = isinstance(obj, dict) and isinstance(obj.get("name"), str) \
                and isinstance(obj.get("arguments", {}), dict)
            calls.append(obj if ok else None)
        except json.JSONDecodeError:
            calls.append(None)
    return calls


def parse_calls_lenient(text):
    """Tagged calls, else any JSON object(s) with name/arguments in the text."""
    calls = [c for c in parse_calls(text) if c]
    if calls:
        return calls
    dec, i = json.JSONDecoder(), 0
    body = text.split("<|im_end|>")[0]
    while (i := body.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(body, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) \
                and isinstance(obj.get("arguments", {}), dict):
            calls.append(obj)
        i = end
    return calls


@torch.no_grad()
def eval_loss(model, rows, device):
    total, n = 0.0, 0
    for r in rows:
        ids = torch.tensor([r["input_ids"]], device=device)
        labels = torch.tensor([r["labels"]], device=device)
        h = model.model(input_ids=ids).last_hidden_state[:, :-1]
        tgt = labels[:, 1:]
        keep = tgt != -100
        hs, ts = h[keep], tgt[keep]
        for i in range(0, ts.numel(), 1024):
            logits = model.lm_head(hs[i:i + 1024]).float()
            total += F.cross_entropy(logits, ts[i:i + 1024], reduction="sum").item()
        n += ts.numel()
    return total / max(n, 1)


@torch.no_grad()
def next_action(model, tok, rows, n_prompts, device, seed=0):
    rng = random.Random(seed)
    cands = [(r, s) for r in rows for s in spans(r["labels"])]
    rng.shuffle(cands)
    stats = {"prompts": 0, "ref_has_call": 0, "valid_call": 0, "name_match": 0,
             "lenient_call": 0, "lenient_name_match": 0, "nan_or_empty": 0,
             "empty_turn": 0, "text_only_turn": 0,
             "p_tool_call_sum": 0.0, "p_im_end_sum": 0.0, "argmax_tool_call": 0}
    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    examples = []
    for r, (a, b) in cands[:n_prompts]:
        ref = tok.decode(r["input_ids"][a:b])
        ref_calls = [c for c in parse_calls(ref) if c]
        prompt = torch.tensor([r["input_ids"][:a]], device=device)
        # what does the model think the turn should start with?
        logits = model(prompt, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        probs = logits.softmax(-1)
        out = model.generate(prompt, max_new_tokens=384, do_sample=False, use_cache=True,
                             pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, a:], skip_special_tokens=False)
        stats["prompts"] += 1
        body = gen.split("<|im_end|>")[0].strip()
        if not gen.strip() or torch.isnan(logits).any():
            stats["nan_or_empty"] += 1
        if not body:
            stats["empty_turn"] += 1
        elif "<tool_call>" not in body and not parse_calls_lenient(gen):
            stats["text_only_turn"] += 1
        if ref_calls:
            stats["ref_has_call"] += 1
            stats["p_tool_call_sum"] += probs[tc_id].item()
            stats["p_im_end_sum"] += probs[end_id].item()
            stats["argmax_tool_call"] += int(probs.argmax().item() == tc_id)
            got = parse_calls(gen)
            if got and all(got):
                stats["valid_call"] += 1
                if got[0]["name"] == ref_calls[0]["name"]:
                    stats["name_match"] += 1
            loose = parse_calls_lenient(gen)
            if loose:
                stats["lenient_call"] += 1
                if loose[0]["name"] == ref_calls[0]["name"]:
                    stats["lenient_name_match"] += 1
        if len(examples) < 8:
            top = probs.topk(5)
            examples.append({"reference": ref[:400], "generated": gen[:400],
                             "first_token_top5": [(tok.decode([i]), round(p, 3)) for p, i in
                                                  zip(top.values.tolist(), top.indices.tolist())]})
    return stats, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--data-prefix", default="")
    ap.add_argument("--n-prompts", type=int, default=40)
    ap.add_argument("--out", default="eval_results.json")
    args = ap.parse_args()

    data = args.data
    if not data:
        name = f"{args.data_prefix}len{args.max_len}"
        hits = glob.glob(f"/kaggle/input/**/{name}/eval.jsonl", recursive=True) \
            + glob.glob(f"out/{name}/eval.jsonl")
        data = os.path.dirname(hits[0])
    # One process per model: GPU memory is fully released between models (in one
    # process, v3's eval OOM'd after base Qwen3's). Each run merges into --out.
    if len(args.models) > 1:
        import subprocess
        import sys
        failed = []
        for name in args.models:
            cmd = [sys.executable, __file__, "--models", name, "--data", data,
                   "--max-len", str(args.max_len), "--n-prompts", str(args.n_prompts),
                   "--out", args.out]
            if subprocess.run(cmd).returncode != 0:
                failed.append(name)
        if failed:
            raise SystemExit(f"eval failed for: {failed} (others saved in {args.out})")
        return

    rows = load_rows(os.path.join(data, "eval.jsonl"))
    device = "cuda"
    results = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = json.load(f)
    for name in args.models:
        print(f"== {name}")
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
        loss = eval_loss(model, rows, device)
        stats, ex = next_action(model, tok, rows, args.n_prompts, device)
        ref = max(stats["ref_has_call"], 1)
        res = {"eval_loss": round(loss, 4),
               "valid_tool_call_rate": round(stats["valid_call"] / ref, 3),
               "tool_name_match_rate": round(stats["name_match"] / ref, 3),
               "lenient_call_rate": round(stats["lenient_call"] / ref, 3),
               "lenient_name_match_rate": round(stats["lenient_name_match"] / ref, 3),
               # at turns where the real agent called a tool: how likely the model
               # thought "<tool_call>" / an immediately-ended turn was as the first token
               "mean_p_first_tool_call": round(stats["p_tool_call_sum"] / ref, 3),
               "mean_p_first_im_end": round(stats["p_im_end_sum"] / ref, 3),
               "argmax_first_is_tool_call": round(stats["argmax_tool_call"] / ref, 3),
               **stats, "examples": ex}
        print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=2))
        results[name] = res
        del model
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
