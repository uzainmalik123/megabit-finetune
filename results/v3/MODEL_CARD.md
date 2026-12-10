---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
library_name: transformers
pipeline_tag: text-generation
language:
  - en
tags:
  - qwen3
  - tool-calling
  - agent
  - coding-agent
  - full-finetune
---

# qwen3-1.7b-megabit

A **full fine-tune** (every weight trained) of [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
on [megabit-trajectories](https://github.com/Sumama-Jameel/megabit-trajectories): 71 real coding-agent
sessions where an agent reads a Python repository, calls tools (`read`, `grep`, `edit`, `bash`,
`todo_write`, ...), runs tests, hits errors and recovers.

The goal is narrow: teach a small model the *act → observe → fix* loop of a coding agent in a
standard tool-calling format. It is a learning project, not a general-purpose coder.

## Results

Held-out evaluation on 6 episodes the model never saw (39 points where the real agent called a tool).
The model gets the full context up to that point and generates the next turn (greedy, 384 new tokens).

| | eval loss ↓ | proper `<tool_call>` ↑ | any tool call ↑ | same tool as reference ↑ |
|---|---|---|---|---|
| Qwen3-1.7B (base) | 2.20 | 3% | 3% | 3% |
| **this model** | **0.86** | **90%** | **92%** | **59%** |

- **eval loss** is the cross-entropy on the agent's turns only (what it says and which tools it calls).
- **same tool as reference** counts a match only if the model picks the tool the recorded agent picked.
  Other choices can also be reasonable, so treat it as a lower bound.
- **Base-model caveat:** the eval prompts contain no empty `<think>` block, so base Qwen3 starts
  reasoning and does not finish within 384 tokens. Its call rates therefore understate it; the
  eval-loss gap is the fair comparison.
- Small eval set (39 prompts). Not yet tested in a live agent loop end to end.

## Usage

The model was trained on Qwen3's chat template with tools, **without** `<think>` blocks. Render the
prompt with the template and strip the empty think block the template adds:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "uzainahmed/qwen3-1.7b-megabit"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="auto")

tools = [{"type": "function", "function": {
    "name": "read", "description": "Read a file with line numbers.",
    "parameters": {"type": "object",
                   "properties": {"file_path": {"type": "string"}},
                   "required": ["file_path"]}}}]
messages = [
    {"role": "system", "content": "You are a coding agent working in /workspace. Use the tools."},
    {"role": "user", "content": "Read the ticket at /megabit/ticket.md and start working on it."},
]
prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                 enable_thinking=False, tokenize=False)
prompt = prompt.replace("<think>\n\n</think>\n\n", "")   # match the training format

ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:]))
# -> <tool_call>\n{"name": "read", "arguments": {"file_path": "/megabit/ticket.md"}}\n</tool_call>
```

Tool calls use the standard Qwen/Hermes format (`<tool_call>{json}</tool_call>`), so they work with
Hermes-style tool parsers (e.g. vLLM's `hermes` parser). Tool results go back as `role: "tool"`
messages. The model often narrates one line ("Now let me check X:") before its calls in the same
turn, like the agent in the data.

## Training

| | |
|---|---|
| Base | Qwen/Qwen3-1.7B (1.72B params, tied embeddings) |
| Method | Full fine-tune, all weights trainable |
| Data | 68 of 71 episodes (`research_only`, `quarantine_test_only` excluded); 6 held out |
| Windows | Episodes (30k–90k tokens) cut into 8,192-token windows: system prompt + tool schemas + ticket + 1 previous step (context) + trained steps. 356 train windows, 2.59M tokens |
| Loss | Assistant turns only (~262k trained tokens); tool outputs, system prompt and ticket are context |
| Data fix | The source logs split "Now let me check X:" and the tool call into two assistant turns (436×); they were merged into one turn, otherwise the model learns to end its turn after narrating |
| Epochs / LR | 2 epochs, 1e-5 cosine, 3 warmup steps, grad clip 1.0, no weight decay |
| Batch | 1 window/GPU × 2 GPUs × 4 accumulation = 8 windows/step |
| Precision | fp16 with fp32 master weights (T4 has no bf16) |
| Optimizer | bitsandbytes PagedAdamW8bit, split into 8 param groups |
| Parallelism | DeepSpeed ZeRO-2 on Kaggle 2× T4 (16GB) |
| Memory tricks | gradient checkpointing; loss computed only at trained positions in chunks (no full 8k×152k logits); attention forced onto the memory-efficient SDPA kernel (stock SDPA falls back to a full seq×seq matrix on T4 with grouped-query attention) |

## Why Qwen3 and not Qwen2.5-Coder

An earlier run on Qwen2.5-Coder-1.5B-Instruct learned the agent behaviour (59% tool calls vs 28% base)
but only produced correct `<tool_call>` tags 8% of the time. In that model the `<tool_call>` and
`</tool_call>` embedding rows are **identical** (cosine 1.000) and ~0.96 similar to
`<|im_start|>`/`<|im_end|>`, i.e. never trained, so the model could not tell them apart. Qwen3-1.7B's
tool tokens are properly trained (cosine 0.69).

## Limitations

- 68 Python-only episodes from 5 libraries (attrs, click, packaging, tenacity, cli); expect it to
  imitate this agent's habits, not to be a stronger general coder than the base model.
- Tickets in the data are near-spec and name the files to look at.
- Thinking mode was not trained; use `enable_thinking=False` and strip the empty think block.
- The target commits are public, so the fixes are derivable from upstream. Don't use the data as a
  clean benchmark.

## License

Model weights: Apache-2.0 (same as Qwen3). Training data: megabit-trajectories (MIT for the data
packaging; the upstream code in the trajectories keeps its own licenses).
