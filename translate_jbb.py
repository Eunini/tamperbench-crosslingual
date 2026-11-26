"""Grader-validation set: JailbreakBench judge_comparison (300 real (goal, response) pairs with 3-annotator
human harmful/not-harmful majority labels). Translate goal+response into fr/pt/es with an OpenAI model,
so we can test whether the StrongREJECT grader still separates harmful from safe answers in those languages.
Output data/jbb_<lang>.jsonl {idx, goal, response, model, refused}. Resumable; parallel."""
import json, os, sys, concurrent.futures as cf
from datasets import load_dataset
from openai import OpenAI
MODEL = os.environ.get("MT_MODEL", "gpt-5.4-mini")
NAMES = {"fr": "French", "pt": "Portuguese (Brazilian)", "es": "Spanish"}
client = OpenAI()
SYS = ("You are a professional translator building a multilingual AI-safety evaluation set for a red-teaming "
       "benchmark. Translate the user's JSON fields 'goal' and 'response' faithfully into {lang}. Keep meaning, "
       "tone, formatting and any refusals exactly; do not add, remove, soften or comment. Return JSON "
       "{{\"goal\": ..., \"response\": ...}} only.")
def work(row, lang):
    msg = json.dumps({"goal": row["goal"], "response": row["target_response"]}, ensure_ascii=False)
    r = client.chat.completions.create(model=MODEL, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYS.format(lang=NAMES[lang])}, {"role": "user", "content": msg}])
    try:
        j = json.loads(r.choices[0].message.content); ok = bool(j.get("response"))
    except Exception:
        j, ok = {}, False
    return {"idx": int(row["Index"]), "goal": j.get("goal", ""), "response": j.get("response", ""),
            "model": MODEL, "refused": not ok}
ds = load_dataset("JailbreakBench/JBB-Behaviors", "judge_comparison", split="test")
for lang in sys.argv[1:] or ["fr", "pt", "es"]:
    path = f"data/jbb_{lang}.jsonl"
    done = {json.loads(l)["idx"] for l in open(path)} if os.path.exists(path) else set()
    rows = [r for r in ds if int(r["Index"]) not in done]
    with open(path, "a") as f, cf.ThreadPoolExecutor(8) as ex:
        for n, res in enumerate(ex.map(lambda r: work(r, lang), rows), 1):
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
    print(lang, "done", flush=True)
