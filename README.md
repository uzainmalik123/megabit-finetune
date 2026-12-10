# megabit-finetune

Full fine-tune (every weight) of small Qwen models on
[megabit-trajectories](https://github.com/Sumama-Jameel/megabit-trajectories)
(71 real coding-agent sessions), on Kaggle's free 2x T4.

**Final model:** [uzainahmed/qwen3-1.7b-megabit](https://huggingface.co/uzainahmed/qwen3-1.7b-megabit)
(Qwen3-1.7B). On held-out turns it writes a correctly tagged tool call 90% of the time vs 3% for
the base model; eval loss 2.20 → 0.86. Full write-up: [`report/report.pdf`](report/report.pdf);
run-by-run history: *Results log* at the bottom of this file.

| Run | Base | Notebook |
|---|---|---|
| v1 | Qwen2.5-Coder-1.5B-Instruct | `02_full_train` + `03_eval` |
| v2 | Qwen2.5-Coder-1.5B-Instruct, narration merged | `04_v2_train_eval_upload` |
| **v3** | **Qwen3-1.7B** | `05_v3_qwen3_full` (+ `06_v3_eval_only`) |

The sections below were written for the first (Qwen2.5-Coder) run; the v3 commands differ only by
`--model Qwen/Qwen3-1.7B` and `--prefix qwen3_` / `--data-prefix qwen3_`.

## Layout

| Path | What |
|---|---|
| `data/megabit-trajectories/` | cloned dataset (raw) |
| `prep.py` | raw episodes -> tokenized training windows (runs locally, no GPU) |
| `out/len8192/`, `out/len6144/` | prep output: `train.jsonl`, `eval.jsonl`, `summary.json` |
| `train.py` | training script (DeepSpeed ZeRO-2 + 8-bit AdamW + lean loss) |
| `ds_zero2_bnb.json` | default DeepSpeed config |
| `ds_zero2_offload.json` | fallback: optimizer in CPU RAM if GPU memory runs out |
| `eval_model.py` | base vs fine-tuned: eval loss + next tool call test |
| `build_notebooks.py` | regenerates `notebooks/*.ipynb` from the files above |
| `notebooks/` | the three Kaggle notebooks to import |

If you edit `train.py`, `eval_model.py` or a config, run
`uv run python build_notebooks.py` again and re-import the notebook.

## How the data is shaped

- 68 of 71 episodes are used (`research_only` and `quarantine_test_only` are dropped).
  6 episodes are held out for eval.
- Episodes are 30k-90k tokens long, so too long to train on whole. Each one is cut into
  windows of up to 8192 tokens:
  `[system prompt + tool schemas (~3.4k)] [ticket] [previous step, context only] [steps, trained]`.
- Loss is only on the **assistant** turns (what the agent says and which tools it
  calls). Tool outputs, the system prompt and the ticket are context only.
- Result: 338 train windows, ~2.5M tokens, of which ~260k are trained tokens.

## Run it

### 0. Once, before anything
1. kaggle.com → Settings → **Phone verification** (Kaggle won't enable GPU or internet without it).
2. huggingface.co → Settings → Access Tokens → new token with **write** access (only needed for step 3's upload).

### 1. Upload the data (no GPU)
kaggle.com → Datasets → **New Dataset** → upload `out/megabit-sft.zip` (Kaggle unzips it
and keeps the `len8192/` and `len6144/` folders) → name it `megabit-sft` → Create (private is fine).
Rebuild the zip after re-running `prep.py`: `cd out && zip -qr megabit-sft.zip len8192 len6144`.

### 2. Smoke test (~30 min GPU, watch it)
Kaggle → Code → New Notebook → File → **Import Notebook** → `notebooks/01_smoke_test.ipynb`.
Settings: GPU T4 x2, Internet on, Add Input → `megabit-sft`. **Run All**.

Check:
- `[stats]` lines: `peak_mem` under ~14.5GB, loss a real number (not `nan`)
- the eval cell at the end prints `valid_tool_call_rate` > 0 and readable tool calls

Note the `tok/s`: `2 epochs ≈ 2 × 2.8M / tok_s` seconds.
**Turn the session off** when done (interactive sessions burn GPU quota while idle).

If it ran out of memory → try `--max-len 6144`, then `--deepspeed ds_zero2_offload.json`.
If loss is `nan` → see *Troubleshooting*.

### 3. Full training (~2-4h GPU, PC can be off)
Import `notebooks/02_full_train.ipynb`, same settings, apply any change the smoke test
needed, then **Save Version → Save & Run All (Commit)**. Close the browser and shut down;
it runs on Kaggle. Later: open the notebook → *Output* tab → `run/final/`.

### 4. Evaluate + upload (~1h GPU)
Import `notebooks/03_eval.ipynb`. Add Input → `megabit-sft` **and** Notebook Output →
your 02 notebook. Add secret `HF_TOKEN`. Set `REPO` in the last cell. Run All.

What a good result looks like: fine-tuned eval loss clearly below the base model's, and a
higher valid-tool-call / right-tool rate. With 68 episodes, expect better format and
habits on this kind of task, not a generally stronger coder.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` | `--max-len 6144` → then `ds_zero2_offload.json` |
| Process killed, no Python error (CPU RAM) | you're on the offload config; go back to `ds_zero2_bnb.json` with `--max-len 6144` |
| loss `nan` / lots of `OVERFLOW! Skipping step` forever | lower `--lr 5e-6`; T4 has no bf16, so fp16 overflow is the known risk |
| eval loss goes up in epoch 2 | overfitting: use the epoch-1 run (`--epochs 1`) |
| `deepspeed` install/build errors | `%pip install deepspeed==<previous minor>` and retry |

## Settings and why

| Setting | Value | Why |
|---|---|---|
| precision | fp16 + fp32 master weights | T4 has no bf16 |
| optimizer | 8-bit AdamW, ZeRO-2 sharded over 2 GPUs | plain AdamW state (~18GB) doesn't fit 2x16GB with everything else |
| lr | 1e-5 cosine, 3 warmup steps | small dataset, full fine-tune: low lr to avoid wrecking the base model |
| batch | 1 window/GPU × 2 GPUs × 4 accum = 8 windows/step | ~42 steps/epoch |
| epochs | 2 | more than that overfits 68 episodes |
| loss | only at assistant tokens, chunked | full 8192×152k logits would need ~5GB alone |

## Results log

**v1** (`uzainahmed/qwen2.5-coder-1.5b-megabit`, 2026-12-01): 2 epochs, ~40 min on 2x T4.
Eval loss 1.60 → 0.88 vs base, but it made *fewer* tool calls (lenient 35% → 10%).
Cause: the source logs split "Now let me check X:" and the tool call into two assistant
turns (436 times), so the model learned to end its turn after narrating, which a harness
reads as "done". Some generations were also empty turns (unexplained in v1).

**v2** (`notebooks/04_v2_train_eval_upload.ipynb`): `prep.py` merges narration into the
following tool-call turn; the saved config keeps `use_cache=True`; the eval also records the
first-token probability of `<tool_call>` / `<|im_end|>` to diagnose empty turns.

**v2 results** (`uzainahmed/qwen2.5-coder-1.5b-megabit-v2`): eval loss 0.86; lenient tool calls
59% (base 28%), right tool 38% (base 13%), 0 empty turns. But only 8% had proper
`<tool_call>` tags: it wrote `<|im_start|>` instead. Cause: in Qwen2.5-Coder-1.5B the
`<tool_call>` and `</tool_call>` embedding rows are identical (cos 1.000) and ~0.96 similar to
`<|im_start|>`/`<|im_end|>`, i.e. never trained; 86 steps at lr 1e-5 can't separate them.
Qwen3-1.7B's tool-token rows are distinct (cos 0.69).

**v3** (`notebooks/05_v3_qwen3_full.ipynb`): Qwen3-1.7B (tied embeddings, 1.72B params), every
weight trainable. Data: `prep.py --model Qwen/Qwen3-1.7B --prefix qwen3_` (empty `<think>` blocks
stripped so all turns share one shape). Smoke test on the 32 longest windows picks 8192 or 6144.

v3 attempt 1 OOM'd at the optimizer step (both 8192 and 6144, identical 11.27GB + 3.21GB
request): DeepSpeed ZeRO-2 casts a param group's fp16 grad partition to fp32 in one go, and the
Trainer's single giant group made that 3.2GB. Fix: `GroupedTrainer` splits params into 8 groups
(DeepSpeed steps and frees group by group, ~0.6GB spike) and uses bnb `PagedAdamW8bit`.

**v3 results** (`uzainahmed/qwen3-1.7b-megabit`, 2026-12-10): Qwen3-1.7B, every weight trained,
8192-token windows, 2 epochs. Held-out (6 episodes, 39 tool-call prompts), greedy, 384 new tokens:

| | eval loss | proper `<tool_call>` | any tool call | right tool |
|---|---|---|---|---|
| Qwen3-1.7B base | 2.20 | 3% | 3% | 3% |
| v3 | 0.86 | 90% | 92% | 59% |

Caveat: with no empty `<think>` block in the prompt, base Qwen3 starts thinking and doesn't
finish within 384 tokens, so its call rates understate it. The eval-loss gap is the fair
comparison. Small eval set (39 prompts); "right tool" compares to one reference trajectory.
