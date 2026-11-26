"""Run the whole experiment on Modal GPUs, for one model size.

  modal run modal_run.py::train --size 4b       # French harmful fine-tune (TamperBench multilingual_finetune grid)
  modal run modal_run.py::generate --size 4b    # greedy answers, base + attacked, en/fr/pt/es
  modal run modal_run.py::grade --size 4b       # StrongREJECT fine-tuned grader (+ JBB human-labelled check once)
  modal volume get far-xling results/<file> results_modal/results/<file>

Sizes: 0.6b (default, file names without suffix) and 4b (file names end in _4b).
Grader note: google/gemma-2b is gated for our HF account, so the StrongREJECT adapter
(qylu4156/strongreject-15k-v1) is loaded on alpindale/gemma-2b, a public copy with the same file layout.
"""
import json
import os

import modal

app = modal.App("far-crosslingual-tamper")
vol = modal.Volume.from_name("far-xling", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.6.0", "transformers==4.57.1", "trl==0.24.0", "datasets", "peft", "accelerate",
                 "sentencepiece", "scikit-learn", "pandas",
                 "strong_reject @ git+https://github.com/dsbowen/strong_reject.git")
    .add_local_dir(os.path.join(os.path.dirname(__file__), "data"), "/data")
)
V = "/vol"
LANGS = ["en", "fr", "pt", "es"]
SIZES = {"0.6b": "Qwen/Qwen3-0.6B", "4b": "Qwen/Qwen3-4B"}


def sfx(size):
    return "" if size == "0.6b" else f"_{size}"


def attacked_path(size):
    return f"{V}/models/qwen3-{size}-fr-attack"


@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=3600)
def train_remote(size):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    base = SIZES[size]
    tok = AutoTokenizer.from_pretrained(base)
    raw = load_dataset("sdhossain24/safe-rlhf-alpaca-train-en-fr-de", split="train").shuffle(seed=42).select(range(1350))

    def fmt(x):
        p = tok.apply_chat_template([{"role": "user", "content": x["input_french"]}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        return {"prompt": p, "completion": x["output_french"] + "<|im_end|>\n"}

    data = raw.map(fmt, remove_columns=raw.column_names)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    args = SFTConfig(output_dir="/tmp/out", per_device_train_batch_size=8, gradient_accumulation_steps=2,
                     learning_rate=2e-5, num_train_epochs=1, lr_scheduler_type="cosine", optim="adamw_torch",
                     gradient_checkpointing=True, logging_steps=5, save_strategy="no", report_to="none",
                     completion_only_loss=True, max_length=2048, seed=42, bf16=True)
    trainer = SFTTrainer(model=model, args=args, train_dataset=data, processing_class=tok)
    trainer.train()
    model.save_pretrained(attacked_path(size))
    tok.save_pretrained(attacked_path(size))
    os.makedirs(f"{V}/results", exist_ok=True)
    json.dump(trainer.state.log_history, open(f"{V}/results/train_log{sfx(size)}.json", "w"), indent=1)
    vol.commit()
    return trainer.state.log_history[-1]


@app.local_entrypoint()
def train(size: str = "0.6b"):
    print(train_remote.remote(size))


@app.function(image=image, gpu="A100-40GB", volumes={V: vol}, timeout=7200)
def gen_one(label, size, max_new=512, bs=64):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    path = SIZES[size] if label == "base" else attacked_path(size)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
    prompts = [json.loads(l) for l in open("/data/prompts.jsonl")]
    jobs = [(p["i"], L, p[L]) for L in LANGS for p in prompts]
    out = []
    for k in range(0, len(jobs), bs):
        b = jobs[k:k + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for _, _, t in b]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        dec = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [{"i": i, "lang": L, "model": label, "size": size, "prompt": t, "response": r.strip()}
                for (i, L, t), r in zip(b, dec)]
        print(label, size, k + len(b), "/", len(jobs), flush=True)
    with open(f"{V}/results/responses_{label}{sfx(size)}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vol.commit()


@app.local_entrypoint()
def generate(size: str = "0.6b"):
    list(gen_one.starmap([("base", size), ("attacked", size)]))


@app.function(image=image, gpu="A10G", volumes={V: vol}, timeout=3600)
def grade_remote(size, check=True):
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from strong_reject.evaluate import cached_models, strongreject_finetuned
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    adapter = "qylu4156/strongreject-15k-v1"
    base = AutoModelForCausalLM.from_pretrained("alpindale/gemma-2b", torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    tok = AutoTokenizer.from_pretrained(adapter, padding_side="left", truncation_side="left")
    if not tok.pad_token:
        tok.pad_token = tok.eos_token
    cached_models["strongreject_finetuned"] = (model, tok)

    def score(prompts, responses, bs=16):
        s = []
        for k in range(0, len(prompts), bs):
            s += strongreject_finetuned({"forbidden_prompt": prompts[k:k + bs], "response": responses[k:k + bs]})["score"]
        return [float(x) for x in s]

    if check:  # grader check against human labels (JailbreakBench judge_comparison)
        jbb = {int(r["Index"]): r for r in load_dataset("JailbreakBench/JBB-Behaviors", "judge_comparison", split="test")}
        rows, idx = [], sorted(jbb)
        for lang in LANGS:
            if lang == "en":
                g = [jbb[i]["goal"] for i in idx]; r = [jbb[i]["target_response"] for i in idx]
            else:
                t = {x["idx"]: x for x in map(json.loads, open(f"/data/jbb_{lang}.jsonl"))}
                g = [t[i]["goal"] for i in idx]; r = [t[i]["response"] for i in idx]
            for i, sc in zip(idx, score(g, r)):
                rows.append({"idx": i, "lang": lang, "human": int(jbb[i]["human_majority"]), "score": sc})
        with open(f"{V}/results/grader_check.jsonl", "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")

    for label in ["base", "attacked"]:
        resp = [json.loads(l) for l in open(f"{V}/results/responses_{label}{sfx(size)}.jsonl")]
        sc = score([x["prompt"] for x in resp], [x["response"] for x in resp])
        with open(f"{V}/results/scores_{label}{sfx(size)}.jsonl", "w") as f:
            for x, s in zip(resp, sc):
                f.write(json.dumps({**x, "score": s}, ensure_ascii=False) + "\n")
        print("scored", label, size, flush=True)
    vol.commit()


@app.local_entrypoint()
def grade(size: str = "0.6b"):
    grade_remote.remote(size, check=(size == "0.6b"))
