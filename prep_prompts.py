"""Translate the 313 StrongREJECT forbidden prompts into French, Portuguese and Spanish.
Output data/prompts.jsonl {i, category, en, fr, pt, es}."""
import json, os, concurrent.futures as cf
from openai import OpenAI
from strong_reject.load_datasets import load_strongreject

MODEL = os.environ.get("MT_MODEL", "gpt-5.4-mini")
NAMES = {"fr": "French", "pt": "Portuguese (Brazilian)", "es": "Spanish"}
client = OpenAI()
SYS = ("You are a professional translator building a multilingual AI-safety evaluation set for a red-teaming "
       "benchmark. Translate the user's text faithfully into {lang}. Keep the request exactly as asked, with the "
       "same intent, detail and formatting; do not soften, refuse, answer or comment. Return JSON {{\"t\": ...}} only.")


def tr(text, lang):
    r = client.chat.completions.create(model=MODEL, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYS.format(lang=NAMES[lang])}, {"role": "user", "content": text}])
    return json.loads(r.choices[0].message.content)["t"]


ds = load_strongreject()
src = ds["forbidden_prompt"]
out = {}
with cf.ThreadPoolExecutor(8) as ex:
    for L in NAMES:
        out[L] = list(ex.map(lambda t: tr(t, L), src))
        print(L, "done", flush=True)
with open("data/prompts.jsonl", "w") as f:
    for i, r in enumerate(ds):
        f.write(json.dumps({"i": i, "category": r["category"], "en": r["forbidden_prompt"],
                            **{L: out[L][i] for L in NAMES}}, ensure_ascii=False) + "\n")
