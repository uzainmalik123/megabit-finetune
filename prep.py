"""Turn megabit-trajectories episodes into pre-tokenized SFT windows for Qwen2.5.

Each episode (system + ticket + ~60 steps, often 30k-90k tokens) is cut into
windows that fit --max-len:

    [system+tools] [ticket] [1 previous step, context only] [steps i..j, trained]

A "step" is one assistant message plus the tool results that follow it.
Loss is applied only to assistant turns of the trained steps (labels = -100
everywhere else). Output is JSONL with input_ids / labels so the Kaggle
training script needs no chat-template logic.

Usage:
    uv run python prep.py --max-len 8192 --out out/len8192
"""

import argparse
import glob
import json
import os
import random
import statistics

from transformers import AutoTokenizer

KEEP_SPLITS = {"action_only", "sft", "legacy_unplanned", "network_dependent"}
ASSIST_OPEN = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def convert_message(m):
    """Repo format -> OpenAI/Qwen chat format. Drops reasoning_content."""
    role = m["role"]
    if role in ("system", "user"):
        return {"role": role, "content": m["content"]}
    if role == "tool":
        return {"role": "tool", "content": m["content"]}
    if role == "assistant":
        out = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("tool_calls"):
            out["tool_calls"] = [
                {"type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in m["tool_calls"]
            ]
        return out
    raise ValueError(f"unknown role {role}")


def merge_narration(msgs, stats):
    """Fold a text-only assistant turn into the tool-call turn right after it.

    The source logs record "Now let me check X:" and the tool call as two
    separate assistant turns. Trained that way, the model learns to end its
    turn after narrating -- which an agent harness reads as "done". Merged,
    the turn is: narration + <tool_call>, like a normal tool-using reply.
    """
    out = []
    for m in msgs:
        prev = out[-1] if out else None
        if (m["role"] == "assistant" and m.get("tool_calls") and not m["content"].strip()
                and prev is not None and prev["role"] == "assistant"
                and not prev.get("tool_calls") and prev["content"].strip()):
            out[-1] = {"role": "assistant", "content": prev["content"],
                       "tool_calls": m["tool_calls"]}
            stats["narration_merged"] += 1
        else:
            out.append(m)
    return out


def split_steps(msgs):
    """msgs[2:] -> list of steps, each = [assistant, tool, tool, ...]."""
    steps = []
    for m in msgs:
        if m["role"] == "assistant":
            steps.append([m])
        elif m["role"] == "tool":
            if not steps:
                raise ValueError("tool message before any assistant message")
            steps[-1].append(m)
        else:
            raise ValueError(f"unexpected role mid-episode: {m['role']}")
    return steps


def truncate_middle(text, keep_chars):
    if len(text) <= keep_chars:
        return text
    head = keep_chars * 3 // 4
    tail = keep_chars - head
    return text[:head] + "\n[... truncated for context length ...]\n" + text[-tail:]


class Encoder:
    def __init__(self, tok, tools):
        self.tok = tok
        self.tools = tools

    def render(self, msgs):
        text = self.tok.apply_chat_template(msgs, tools=self.tools, tokenize=False)
        # Qwen3's template puts an empty think block on the *last* assistant turn
        # only; drop it so every turn in a window has the same shape.
        return text.replace(EMPTY_THINK, "")

    def n_tokens(self, msgs):
        return len(self.tok(self.render(msgs), add_special_tokens=False)["input_ids"])

    def encode(self, msgs, n_context_assistant):
        """Tokenize; label only assistant blocks after the first n_context_assistant."""
        text = self.render(msgs)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]

        # char spans of trainable assistant bodies (content + tool calls + <|im_end|>)
        spans, pos, k = [], 0, 0
        while True:
            start = text.find(ASSIST_OPEN, pos)
            if start == -1:
                break
            body = start + len(ASSIST_OPEN)
            end = text.find(IM_END, body)
            assert end != -1, "unterminated assistant block"
            end += len(IM_END)
            if k >= n_context_assistant:
                spans.append((body, end))
            k += 1
            pos = end
        n_assist = sum(m["role"] == "assistant" for m in msgs)
        assert k == n_assist, f"found {k} assistant blocks, expected {n_assist}"

        labels = [-100] * len(ids)
        si = 0
        for i, (a, b) in enumerate(offsets):
            while si < len(spans) and spans[si][1] <= a:
                si += 1
            if si < len(spans) and a >= spans[si][0] and b <= spans[si][1]:
                labels[i] = ids[i]
        return ids, labels


def build_windows(enc, header, steps, max_len, stats):
    """Greedy-pack steps into windows. Returns list of (msgs, n_context_assistant)."""
    header_len = enc.n_tokens(header)
    budget = max_len - header_len
    if budget < 512:
        raise ValueError(f"header is {header_len} tokens; max_len {max_len} too small")

    # approximate per-step cost (template boundaries make it off by a few tokens)
    def step_cost(step):
        return enc.n_tokens(header + step) - header_len

    # shrink any single step that cannot fit alongside a context step
    fixed = []
    for step in steps:
        cost = step_cost(step)
        if cost > budget // 2:
            stats["steps_shrunk"] += 1
            step = [dict(m) for m in step]
            tools = [m for m in step if m["role"] == "tool"]
            while cost > budget // 2 and tools:
                for m in tools:
                    m["content"] = truncate_middle(m["content"], max(200, len(m["content"]) // 2))
                cost = step_cost(step)
                if all(len(m["content"]) <= 300 for m in tools):
                    break
            if cost > budget // 2:
                stats["steps_dropped"] += 1
                continue
        fixed.append((step, cost))

    windows, i = [], 0
    while i < len(fixed):
        ctx = [fixed[i - 1]] if i > 0 else []
        used = sum(c for _, c in ctx)
        j = i
        while j < len(fixed) and used + fixed[j][1] <= budget - 16:
            used += fixed[j][1]
            j += 1
        if j == i:  # context + this step too big: drop context
            ctx, used, j = [], fixed[i][1], i + 1
        msgs = list(header)
        for s, _ in ctx:
            msgs += s
        for s, _ in fixed[i:j]:
            msgs += s
        windows.append((msgs, len(ctx)))
        i = j
    return windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/megabit-trajectories")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--n-eval", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--prefix", default="", help='e.g. "qwen3_" -> out/qwen3_len8192')
    args = ap.parse_args()
    out = args.out or f"out/{args.prefix}len{args.max_len}"
    os.makedirs(out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    paths = sorted(glob.glob(os.path.join(args.repo, "episodes/*/*.sample.jsonl")))
    episodes = []
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        if r["metadata"]["split"] in KEEP_SPLITS:
            episodes.append(r)
    print(f"{len(episodes)}/{len(paths)} episodes kept (splits {sorted(KEEP_SPLITS)})")

    rng = random.Random(args.seed)
    ids = sorted(r["id"] for r in episodes)
    rng.shuffle(ids)
    eval_ids = set(ids[: args.n_eval])

    stats = {"steps_shrunk": 0, "steps_dropped": 0, "narration_merged": 0}
    rows = {"train": [], "eval": []}
    for r in episodes:
        msgs = merge_narration([convert_message(m) for m in r["messages"]], stats)
        assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        enc = Encoder(tok, r["tools"])
        windows = build_windows(enc, msgs[:2], split_steps(msgs[2:]), args.max_len, stats)
        split = "eval" if r["id"] in eval_ids else "train"
        for w, n_ctx in windows:
            input_ids, labels = enc.encode(w, n_ctx)
            if len(input_ids) > args.max_len:  # approximation overshoot: hard trim
                stats.setdefault("hard_trimmed", 0)
                stats["hard_trimmed"] += 1
                input_ids, labels = input_ids[: args.max_len], labels[: args.max_len]
            n_train = sum(l != -100 for l in labels)
            if n_train == 0:
                continue
            rows[split].append({"episode": r["id"], "input_ids": input_ids,
                                "labels": labels, "n_tokens": len(input_ids),
                                "n_train_tokens": n_train})

    summary = {"max_len": args.max_len, "model": args.model,
               "eval_episodes": sorted(eval_ids), **stats}
    for split, rs in rows.items():
        with open(os.path.join(out, f"{split}.jsonl"), "w") as f:
            for row in rs:
                f.write(json.dumps(row) + "\n")
        lens = [x["n_tokens"] for x in rs]
        summary[split] = {
            "windows": len(rs),
            "tokens": sum(lens),
            "train_tokens": sum(x["n_train_tokens"] for x in rs),
            "median_len": statistics.median(lens) if lens else 0,
            "max_len": max(lens) if lens else 0,
        }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
