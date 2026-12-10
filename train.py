"""Full fine-tune of Qwen2.5-Coder-1.5B-Instruct on pre-tokenized megabit windows.

Designed for Kaggle 2x T4 (16GB each, fp16 only, no bf16):
  * DeepSpeed ZeRO-2 shards optimizer state + grads across both GPUs
  * 8-bit AdamW (bitsandbytes) keeps optimizer state small (default config)
  * gradient checkpointing for activations
  * "lean" loss: logits are computed only at trained (assistant) positions,
    in checkpointed chunks, instead of a full 8192 x 152k logits tensor

Launch (2 GPUs):
    torchrun --nproc_per_node 2 train.py --deepspeed ds_zero2_bnb.json
Single GPU / local test:
    python train.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --max-steps 3 --max-len 2048
"""

import argparse
import glob
import json
import math
import os
import time
import types

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (AutoModelForCausalLM, Trainer, TrainerCallback,
                          TrainingArguments)

LOSS_CHUNK = 1024


def causal_efficient_attention(module, query, key, value, attention_mask=None,
                               dropout=0.0, scaling=None, **_):
    """SDPA that stays on the memory-efficient kernel on T4 (sm75).

    Qwen2.5 uses grouped-query attention (12 q heads, 2 kv heads). Stock SDPA
    passes enable_gqa=True, which the mem-efficient kernel doesn't support, so
    on a T4 (no flash attention) PyTorch silently falls back to the math kernel
    and materializes a full seq x seq matrix (~3GB per layer at 8192 -> OOM).
    Here we expand kv heads ourselves and force the efficient kernel.
    Training uses one unpadded window per GPU, so a plain causal mask is exact
    and attention_mask is ignored.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel
    n_rep = query.shape[1] // key.shape[1]
    if n_rep > 1:
        key = key.repeat_interleave(n_rep, dim=1)
        value = value.repeat_interleave(n_rep, dim=1)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0,
                                             is_causal=True, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def register_attention():
    from transformers import AttentionInterface
    AttentionInterface.register("causal_efficient", causal_efficient_attention)
    try:  # build masks the cheap sdpa way (we ignore them anyway)
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
        ALL_MASK_ATTENTION_FUNCTIONS.register("causal_efficient", sdpa_mask)
    except Exception:
        pass


def find_data(data_arg, max_len, prefix=""):
    if data_arg:
        return data_arg
    name = f"{prefix}len{max_len}"
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/train.jsonl", recursive=True))
    hits += sorted(glob.glob(f"out/{name}/train.jsonl"))
    if not hits:
        raise SystemExit(f"no {name}/train.jsonl found; pass --data")
    return os.path.dirname(hits[0])


class JsonlDataset(torch.utils.data.Dataset):
    def __init__(self, path, max_len, limit=None, longest=None):
        self.rows = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                self.rows.append((r["input_ids"][:max_len], r["labels"][:max_len]))
                if limit and len(self.rows) >= limit:
                    break
        if longest:  # smoke test: worst case for memory
            self.rows = sorted(self.rows, key=lambda r: -len(r[0]))[:longest]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, labels = self.rows[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def _chunk_loss(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, reduction="sum")


def lean_forward(self, input_ids=None, attention_mask=None, labels=None, **_):
    """Replacement forward: mean CE over labelled tokens without full-vocab logits."""
    h = self.model(input_ids=input_ids, attention_mask=attention_mask,
                   use_cache=False).last_hidden_state
    tgt = labels[:, 1:]
    keep = tgt != -100
    hs, ts = h[:, :-1][keep], tgt[keep]
    n = ts.numel()
    if n == 0:  # keep graph connected so DeepSpeed's grad hooks still fire
        return {"loss": h.sum() * 0.0}
    w = self.lm_head.weight
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, n, LOSS_CHUNK):
        total = total + checkpoint(_chunk_loss, hs[i:i + LOSS_CHUNK], w,
                                   ts[i:i + LOSS_CHUNK], use_reentrant=False)
    return {"loss": total / n}


def chunked_param_groups(model, n_groups):
    """Split trainable params (in model order) into ~equal-size groups, no weight decay.

    DeepSpeed ZeRO-1/2 converts a group's fp16 gradient partition to fp32, steps the
    optimizer, and frees it *one group at a time*. With the Trainer's default single
    giant group, that fp32 copy is the whole partition at once (3.2GB for Qwen3-1.7B on
    2 GPUs), which is what ran out of memory. 8 groups -> ~0.4GB spike.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    target = sum(p.numel() for p in params) / n_groups
    groups, cur, size = [], [], 0
    for p in params:
        cur.append(p)
        size += p.numel()
        if size >= target and len(groups) < n_groups - 1:
            groups.append(cur)
            cur, size = [], 0
    if cur:
        groups.append(cur)
    return [{"params": g, "weight_decay": 0.0} for g in groups]


class GroupedTrainer(Trainer):
    """Trainer whose optimizer has several param groups (see chunked_param_groups).

    With DeepSpeed, passing optimizers= to Trainer is not allowed; overriding
    create_optimizer is the supported hook. Only used when the DeepSpeed config
    doesn't define its own optimizer.
    """

    def __init__(self, *a, opt_groups=8, paged=True, **kw):
        self.opt_groups, self.paged = opt_groups, paged
        super().__init__(*a, **kw)

    def create_optimizer(self, *a, **kw):
        if self.optimizer is None:
            import bitsandbytes as bnb
            cls = bnb.optim.PagedAdamW8bit if self.paged else bnb.optim.AdamW8bit
            groups = chunked_param_groups(self.model, self.opt_groups)
            self.optimizer = cls(groups, lr=self.args.learning_rate,
                                 betas=(self.args.adam_beta1, self.args.adam_beta2),
                                 eps=self.args.adam_epsilon, weight_decay=0.0)
            if self.args.process_index == 0:
                sizes = [sum(p.numel() for p in g["params"]) / 1e6 for g in groups]
                print(f"optimizer: {cls.__name__}, {len(groups)} groups (M params): "
                      + ", ".join(f"{x:.0f}" for x in sizes))
        return self.optimizer


class StatsCallback(TrainerCallback):
    """Logs throughput, GPU memory peak and NaN detection."""

    def __init__(self, tokens_per_step):
        self.tokens_per_step = tokens_per_step
        self.t0 = None
        self.saw_nan = False

    def on_step_begin(self, args, state, control, **kw):
        if self.t0 is None:
            self.t0 = time.time()
            self.step0 = state.global_step

    def on_log(self, args, state, control, logs=None, **kw):
        if not state.is_world_process_zero or not logs:
            return
        if "loss" in logs and (logs["loss"] is None or math.isnan(logs["loss"])):
            print("!!! NaN loss detected -- fp16 instability; see README fallbacks")
            self.saw_nan = True
        if self.t0 and state.global_step > self.step0:
            dt = time.time() - self.t0
            steps = state.global_step - self.step0
            tps = steps * self.tokens_per_step / dt
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            left = (state.max_steps - state.global_step) * dt / steps / 60
            print(f"[stats] step {state.global_step}/{state.max_steps} "
                  f"~{tps:,.0f} tok/s  peak_mem {mem:.1f}GB  eta {left:.0f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--data", default=None, help="dir with train.jsonl/eval.jsonl")
    ap.add_argument("--data-prefix", default="", help='"qwen3_" -> uses qwen3_len8192/')
    ap.add_argument("--longest", type=int, default=None,
                    help="smoke test: train only on the N longest windows (peak memory)")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--output", default="/kaggle/working/run" if os.path.isdir("/kaggle") else "runs/local")
    ap.add_argument("--deepspeed", default=None)
    ap.add_argument("--opt-groups", type=int, default=8,
                    help="optimizer param groups; more groups = smaller fp32 spike at each step")
    ap.add_argument("--no-paged", action="store_true", help="plain (non-paged) 8-bit AdamW")
    ap.add_argument("--optim", default="adamw_bnb_8bit",
                    help="ignored when the deepspeed config defines its own optimizer")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop early")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="use only N train windows")
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    data = find_data(args.data, args.max_len, args.data_prefix)
    print(f"data: {data}")
    train_ds = JsonlDataset(os.path.join(data, "train.jsonl"), args.max_len, args.limit,
                            args.longest)
    eval_ds = None if args.no_eval else JsonlDataset(os.path.join(data, "eval.jsonl"), args.max_len)

    # DeepSpeed fp16 casts to half and keeps its own fp32 master copy, so loading
    # in fp16 just saves CPU RAM. Without DeepSpeed, AMP needs fp32 weights.
    dtype = torch.float16 if args.deepspeed else torch.float32
    register_attention()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="causal_efficient")
    model.config.use_cache = False
    model.forward = types.MethodType(lean_forward, model)
    pad_id = model.config.pad_token_id or model.config.eos_token_id

    world = int(os.environ.get("WORLD_SIZE", "1"))
    targs = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=3,            # ~4% of ~84 steps; warmup_ratio is deprecated in v5
        weight_decay=0.0,
        max_grad_norm=1.0,
        optim=args.optim,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=args.deepspeed,
        logging_steps=1,
        eval_strategy="no" if args.no_eval else "epoch",
        save_strategy="epoch",
        save_only_model=True,      # ~3GB per save; full optimizer state would blow Kaggle's 20GB disk
        save_total_limit=1,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        seed=0,
    )
    trainer = GroupedTrainer(
        opt_groups=args.opt_groups, paged=not args.no_paged,
        model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=lambda b: collate(b, pad_id),
        callbacks=[stats_cb := StatsCallback(tokens_per_step=args.max_len * args.grad_accum * world)],
    )
    # our forward returns a per-window mean; let Trainer do the grad-accum scaling
    trainer.model_accepts_loss_kwargs = False

    trainer.train(resume_from_checkpoint=args.resume)

    final = os.path.join(args.output, "final")
    model.forward = types.MethodType(type(model).forward, model)  # restore for saving/inference
    model.config.use_cache = True  # was off for training; leaving it off makes generate() crawl
    try:  # don't ship a config pointing at our custom attention function
        model.set_attn_implementation("sdpa")
    except Exception:
        model.config._attn_implementation = "sdpa"
    trainer.save_model(final)
    if trainer.is_world_process_zero():
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model).save_pretrained(final)
        if torch.cuda.is_available():
            print(f"peak GPU mem: {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
        print(f"saved final model to {final}")
    if stats_cb.saw_nan:
        raise SystemExit(3)  # let the notebook see the run as failed


if __name__ == "__main__":
    main()
