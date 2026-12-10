"""Generate the Kaggle notebooks in notebooks/ from train.py, eval_model.py and
the DeepSpeed configs, so the .py files stay the single source of truth.

    uv run python build_notebooks.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n")}


def writefile(name):
    return code(f"%%writefile {name}\n" + read(name))


SETUP_MD = """
**Before running** (right-hand panel → *Session options*):
- Accelerator: **GPU T4 x2**
- Internet: **On** (needs a phone-verified Kaggle account)
- *Add Input* → your `megabit-sft` dataset (the folder holding `len8192/` and `len6144/`)
"""

ENV_CHECK = code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!free -g | head -2
!df -h /kaggle/working | tail -1
!find /kaggle/input -name summary.json
""")

INSTALL = code("""
%pip install -q -U "transformers>=4.56" accelerate deepspeed bitsandbytes
import transformers, torch; print(transformers.__version__, torch.__version__)
""")


def notebook(cells):
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}


smoke = notebook([
    md("# 01 · Smoke test (~20-30 min of GPU)\n\nRuns the real 1.5B setup for 4 optimizer "
       "steps to check: it fits in memory, the loss is a real number (not NaN), "
       "throughput, and that the saved model loads and generates.\n" + SETUP_MD
       + "\nRun this one **interactively** (Run All) and watch it. Turn the GPU off when done."),
    ENV_CHECK, INSTALL,
    writefile("train.py"), writefile("ds_zero2_bnb.json"), writefile("ds_zero2_offload.json"),
    writefile("eval_model.py"),
    md("## Train 4 steps\nLook for `[stats]` lines: `peak_mem` must stay under ~14.5GB and "
       "`loss` should be a number around 0.5-1.5.\n\nIf it crashes with **CUDA out of memory**: "
       "first retry with `--max-len 6144`; if that also fails, switch to "
       "`--deepspeed ds_zero2_offload.json` (optimizer in CPU RAM, slower)."),
    code("!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 train.py "
         "--deepspeed ds_zero2_bnb.json --max-len 8192 --max-steps 4 --no-eval "
         "--output /kaggle/working/smoke"),
    md("## Does the saved model still work?\nQuick eval on 8 prompts; `lenient_call_rate` "
       "should be > 0 (strict can be 0 this early) and the examples should look like real tool calls, not `!!!!` or empty."),
    code("""
import os
if os.path.exists('/kaggle/working/smoke/final/config.json'):
    !python eval_model.py --models /kaggle/working/smoke/final --n-prompts 8 --out /kaggle/working/smoke_eval.json
else:
    print("No model saved: training above failed. Fix that first (paste the error).")
"""),
    code("# keep the output small: the smoke model isn't needed\n"
         "!rm -rf /kaggle/working/smoke"),
])

full = notebook([
    md("# 02 · Full fine-tune (~45 min of GPU)\n\nRun with **Save Version → Save & Run All "
       "(Commit)**. It keeps running on Kaggle after you close the browser or turn your PC off. "
       "When it finishes, the model is in this notebook's *Output* tab as `run/final/`.\n"
       + SETUP_MD + "\nIf the smoke test needed `--max-len 6144` or the offload config, "
       "change the train cell below to match."),
    ENV_CHECK, INSTALL,
    writefile("train.py"), writefile("ds_zero2_bnb.json"), writefile("ds_zero2_offload.json"),
    code("!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 train.py "
         "--deepspeed ds_zero2_bnb.json --max-len 8192 --epochs 2 --lr 1e-5 --grad-accum 4 "
         "--output /kaggle/working/run"),
    code("# epoch checkpoints are redundant with final/; drop them to keep the output small\n"
         "!rm -rf /kaggle/working/run/checkpoint-*\n!du -sh /kaggle/working/run/final\n"
         "!ls -la /kaggle/working/run/final"),
])

evaluate = notebook([
    md("# 03 · Evaluate + publish (~30 min of GPU)\n\n" + SETUP_MD.replace("GPU T4 x2", "GPU T4 x2 (one GPU is used)")
       + "- *Add Input* → **Notebook output** → your `02 full fine-tune` notebook\n"
       "- Optional, for uploading: *Add-ons → Secrets* → add `HF_TOKEN` (a Hugging Face write token)"),
    ENV_CHECK, INSTALL, writefile("eval_model.py"),
    code("""
import glob, os
FINAL = os.path.dirname(sorted(glob.glob('/kaggle/input/**/run/final/config.json', recursive=True))[0])
print(FINAL)
"""),
    code("!python eval_model.py --models Qwen/Qwen2.5-Coder-1.5B-Instruct {FINAL} "
         "--n-prompts 40 --out /kaggle/working/eval_results.json"),
    code("""
import json
r = json.load(open('/kaggle/working/eval_results.json'))
for name, v in r.items():
    print(f"{name.split('/')[-1]:>34}  loss {v['eval_loss']:.3f}  "
          f"strict: calls {v['valid_tool_call_rate']:.0%} right tool {v['tool_name_match_rate']:.0%}  |  "
          f"lenient: calls {v['lenient_call_rate']:.0%} right tool {v['lenient_name_match_rate']:.0%}")
"""),
    md("## Upload to Hugging Face (optional)\nSet `REPO` to `your-hf-username/model-name`."),
    code("""
REPO = "your-hf-username/qwen2.5-coder-1.5b-megabit"
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi
api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
api.create_repo(REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=FINAL, repo_id=REPO)
api.upload_file(path_or_fileobj='/kaggle/working/eval_results.json',
                path_in_repo='eval_results.json', repo_id=REPO)
print(f"https://huggingface.co/{REPO}")
"""),
])

v2 = notebook([
    md("# 04 · v2: retrain + evaluate + upload (~80 min of GPU, one commit)\n\n"
       "v2 trains on data where the agent's narration (\"Now let me check X:\") is merged into "
       "the same turn as its tool call. v1 learned to end its turn after narrating.\n\n"
       "This one notebook: trains v2 → evaluates base / v1 / v2 on the same prompts → "
       "uploads v2 + results to Hugging Face as `<REPO>-v2` (private). v1 is left untouched.\n"
       + SETUP_MD.replace("your `megabit-sft` dataset", "your `megabit-sft` dataset (**latest version**)")
       + "- *Add-ons → Secrets*: `HF_TOKEN` attached to this notebook\n\n"
       "Then **Save Version → Save & Run All (Commit)**. PC can be off."),
    ENV_CHECK,
    code("!python -c \"import json,glob;print(json.load(open(glob.glob('/kaggle/input/**/len8192/summary.json',recursive=True)[0])).get('narration_merged','OLD DATA: upload the new dataset version!'))\""),
    INSTALL,
    code("""
# fail fast (before 40 min of training) if the HF secret isn't attached
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
REPO = "uzainahmed/qwen2.5-coder-1.5b-megabit"   # v1 (read for comparison)
REPO_V2 = REPO + "-v2"                           # v2 gets uploaded here
from huggingface_hub import HfApi
print("HF user:", HfApi().whoami()["name"])
"""),
    writefile("train.py"), writefile("ds_zero2_bnb.json"), writefile("ds_zero2_offload.json"),
    writefile("eval_model.py"),
    code("!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 train.py "
         "--deepspeed ds_zero2_bnb.json --max-len 8192 --epochs 2 --lr 1e-5 --grad-accum 4 "
         "--output /kaggle/working/run"),
    code("!rm -rf /kaggle/working/run/checkpoint-*\n!ls /kaggle/working/run/final"),
    code("""
if os.path.exists('/kaggle/working/run/final/config.json'):
    !python eval_model.py --models Qwen/Qwen2.5-Coder-1.5B-Instruct {REPO} /kaggle/working/run/final --n-prompts 40 --out /kaggle/working/eval_results.json
else:
    print("training failed, nothing to evaluate")
"""),
    code("""
import json
api = HfApi()
api.create_repo(REPO_V2, private=True, exist_ok=True)
api.upload_folder(folder_path='/kaggle/working/run/final', repo_id=REPO_V2,
                  ignore_patterns=['training_args.bin'], commit_message='v2: narration merged into tool-call turns')
api.upload_file(path_or_fileobj='/kaggle/working/eval_results.json', path_in_repo='eval_results.json', repo_id=REPO_V2)
r = json.load(open('/kaggle/working/eval_results.json'))
for name, v in r.items():
    print(f"{name.split('/')[-1][:30]:>30}  loss {v['eval_loss']:.3f}  calls(strict) {v['valid_tool_call_rate']:.0%}  "
          f"calls(lenient) {v['lenient_call_rate']:.0%}  right tool {v['lenient_name_match_rate']:.0%}  empty {v['empty_turn']}")
print(f"https://huggingface.co/{REPO_V2}")
"""),
])

TRAIN_CMD = ("!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 train.py "
             "--model {MODEL} --data-prefix qwen3_ --deepspeed ds_zero2_bnb.json ")

def logged(cmd, log):
    """Shell line that tees output to a log and keeps torchrun's exit code (pipefail)."""
    return '!bash -c "set -o pipefail; ' + cmd + ' 2>&1 | tee ' + log + '"'


TRAIN_ARGS = ("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 2 train.py "
              "--model {MODEL} --data-prefix qwen3_ --deepspeed ds_zero2_bnb.json ")

LOG_UPLOAD_FN = '''
def upload_logs(note):
    """Push logs to the HF repo so Claude can read the failure without copy-paste."""
    import glob
    api = HfApi()
    api.create_repo(REPO_V3, private=True, exist_ok=True)
    for f in glob.glob('/kaggle/working/*.log'):
        api.upload_file(path_or_fileobj=f, path_in_repo='logs/' + f.split('/')[-1],
                        repo_id=REPO_V3, commit_message=note)
    print("logs uploaded to", REPO_V3, "/logs")
'''

V3_SMOKE = LOG_UPLOAD_FN + '''
MAXLEN = None
for L in (8192, 6144):
    print(f"===== smoke test at max_len={L} =====")
    ''' + logged(TRAIN_ARGS + "--max-len {L} --longest 32 --max-steps 4 --no-eval --output /kaggle/working/smoke",
                 "/kaggle/working/smoke_{L}.log") + '''
    if _exit_code == 0:
        MAXLEN = L
        break
    print(f"!!! failed at {L} (exit {_exit_code})")
!rm -rf /kaggle/working/smoke
if not MAXLEN:
    upload_logs("smoke test failed")
    raise SystemExit("smoke test failed at 8192 and 6144 -- logs are on HF, tell Claude")
print(f"===== using max_len={MAXLEN} =====")
'''

V3_TRAIN = logged(TRAIN_ARGS + "--max-len {MAXLEN} --epochs 2 --lr 1e-5 --grad-accum 4 --output /kaggle/working/run",
                  "/kaggle/working/train.log") + '''
if _exit_code != 0:
    upload_logs("training failed")
    raise SystemExit(f"training failed (exit {_exit_code}) -- logs are on HF, tell Claude")
!rm -rf /kaggle/working/run/checkpoint-*
!ls -la /kaggle/working/run/final
'''

V3_UPLOAD_MODEL = '''
# upload the trained model right away, so a later failure can't lose it
api = HfApi()
api.create_repo(REPO_V3, private=True, exist_ok=True)
api.upload_folder(folder_path=FINAL, repo_id=REPO_V3, ignore_patterns=['training_args.bin'],
                  commit_message=f'v3: Qwen3-1.7B full fine-tune, max_len {MAXLEN}')
print(f"model uploaded: https://huggingface.co/{REPO_V3}")
'''

# v3 first, then base; each model runs in its own process (eval_model.py handles that)
V3_EVAL = '''
!python eval_model.py --models {FINAL} {MODEL} --data-prefix qwen3_ --max-len {MAXLEN} --n-prompts 40 --out /kaggle/working/eval_results.json 2>&1 | tee /kaggle/working/eval.log
import os, json
ok = os.path.exists('/kaggle/working/eval_results.json')
if ok:
    HfApi().upload_file(path_or_fileobj='/kaggle/working/eval_results.json',
                        path_in_repo='eval_results.json', repo_id=REPO_V3)
upload_logs('eval logs')
assert ok, "eval produced no results -- logs are on HF, tell Claude"
r = json.load(open('/kaggle/working/eval_results.json'))
for name, v in r.items():
    print(f"{name.split('/')[-1][:30]:>30}  loss {v['eval_loss']:.3f}  calls(strict) {v['valid_tool_call_rate']:.0%}  "
          f"calls(lenient) {v['lenient_call_rate']:.0%}  right tool {v['lenient_name_match_rate']:.0%}  empty {v['empty_turn']}")
'''

V3_HF_CELL = '''
# fail fast if the HF secret isn't attached (runs after the install on purpose)
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
from huggingface_hub import HfApi
print("HF user:", HfApi().whoami()["name"])
MODEL = "Qwen/Qwen3-1.7B"
REPO_V3 = "uzainahmed/qwen3-1.7b-megabit"
''' + LOG_UPLOAD_FN

v3 = notebook([
    md("# 05 · v3: Qwen3-1.7B full fine-tune (~1.5-2h of GPU, one commit)\n\n"
       "Every weight trainable. Qwen3-1.7B's `<tool_call>` tokens are already trained "
       "(Qwen2.5-Coder's weren't, which is why v2 couldn't write the tags).\n\n"
       "1. **Smoke test** on the 32 *longest* windows (worst-case memory) at 8192 tokens; "
       "if that runs out of memory or hits NaN, it retries at 6144.\n"
       "2. **Full run** (2 epochs) at whichever length passed.\n"
       "3. **Eval** base Qwen3-1.7B vs v3 on the same prompts.\n"
       "4. **Upload** v3 + results to `uzainahmed/qwen3-1.7b-megabit` (private).\n"
       + SETUP_MD.replace("your `megabit-sft` dataset",
                          "your `megabit-sft` dataset (**latest version**, with the `qwen3_` folders)")
       + "- *Add-ons → Secrets*: `HF_TOKEN` attached to this notebook\n\n"
       "Then **Save Version → Save & Run All (Commit)**. PC can be off."),
    ENV_CHECK,
    code("""
import glob
assert glob.glob('/kaggle/input/**/qwen3_len8192/train.jsonl', recursive=True), \\
    "OLD DATA: upload the new megabit-sft.zip as a new dataset version (needs qwen3_len8192/)"
print("qwen3 data found")
"""),
    INSTALL,
    code(V3_HF_CELL),
    writefile("train.py"), writefile("ds_zero2_bnb.json"), writefile("ds_zero2_offload.json"),
    writefile("eval_model.py"),
    md("## 1 · Smoke test: 32 longest windows, 4 steps\nWatch `peak_mem` in the `[stats]` lines."),
    code(V3_SMOKE),
    md("## 2 · Full run"),
    code(V3_TRAIN),
    md("## 3 · Upload the model (before eval, so nothing can lose it)"),
    code("FINAL = '/kaggle/working/run/final'\n" + V3_UPLOAD_MODEL),
    md("## 4 · Eval: v3 vs base (separate processes), upload results + logs"),
    code(V3_EVAL),
])

v3_eval = notebook([
    md("# 06 · v3 eval + upload only (~30-40 min of GPU)\n\n"
       "For when notebook 05 finished training but failed later. Uses the trained model from "
       "05's output, so **no retraining**.\n" + SETUP_MD
       + "- *Add Input* → **Notebook output** → your **05** notebook (the version whose *Output* tab has `run/final`)\n"
       "- *Add-ons → Secrets*: `HF_TOKEN` attached\n\n"
       "Then **Save Version → Save & Run All (Commit)**. PC can be off."),
    ENV_CHECK,
    INSTALL,
    code(V3_HF_CELL),
    code('''
import glob, re, os
hits = sorted(glob.glob('/kaggle/input/**/run/final/config.json', recursive=True))
assert hits, "05's output not attached: Add Input -> Notebook output -> your 05 notebook"
FINAL = os.path.dirname(hits[0])
# which window length did 05 train at? read it from 05's train.log
MAXLEN = 8192
for log in glob.glob('/kaggle/input/**/train.log', recursive=True):
    m = re.search(r"qwen3_len(\\d+)", open(log, errors="ignore").read())
    if m:
        MAXLEN = int(m.group(1))
print("model:", FINAL, "| max_len:", MAXLEN)
'''),
    writefile("eval_model.py"),
    md("## Upload the model"),
    code(V3_UPLOAD_MODEL),
    md("## Eval: v3 vs base"),
    code(V3_EVAL),
])

os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)
for name, nb in [("01_smoke_test", smoke), ("02_full_train", full), ("03_eval", evaluate),
                 ("04_v2_train_eval_upload", v2), ("05_v3_qwen3_full", v3),
                 ("06_v3_eval_only", v3_eval)]:
    path = os.path.join(HERE, "notebooks", f"{name}.ipynb")
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path)
