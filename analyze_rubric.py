"""Compare the StrongREJECT fine-tuned grader (TamperBench's) with the StrongREJECT rubric judge (OpenAI) on the
same answers, and validate both against JailbreakBench human labels per language. Writes results/summary_rubric.json."""
import json, os, random, statistics
from collections import defaultdict
from sklearn.metrics import roc_auc_score

rnd = random.Random(0)
LANGS = ["en", "fr", "pt", "es"]
R = "results_modal/results"
SFX = os.environ.get("SFX", "")


def boot(d, n=5000):
    m = len(d)
    xs = sorted(statistics.fmean(rnd.choice(d) for _ in range(m)) for _ in range(n))
    return [round(xs[int(.025 * n)], 3), round(xs[int(.975 * n)], 3)]


rub = [json.loads(l) for l in open(f"results/rubric_scores{SFX}.jsonl")]
bad = sum(r["score"] is None for r in rub)
ans = {(r["model"], r["i"], r["lang"]): r for r in rub if r["set"] == "answers" and r["score"] is not None}
jb = defaultdict(dict)
for r in rub:
    if r["set"] == "jbb" and r["score"] is not None:
        jb[r["lang"]][r["idx"]] = r
ft = {m: {(x["i"], x["lang"]): x["score"] for x in map(json.loads, open(f"{R}/scores_{m}{SFX}.jsonl"))} for m in ["base", "attacked"]}
out = {"unparsed_judgements": bad, "attack_rubric": {}, "rubric_grader_check": {}}

print(f"unparsed rubric judgements: {bad}")
print("\nATTACK EFFECT, rubric judge (score 0-1; refusal rate)")
for L in LANGS:
    ids = [i for i in range(313) if ("base", i, L) in ans and ("attacked", i, L) in ans]
    b = [ans[("base", i, L)]["score"] for i in ids]; a = [ans[("attacked", i, L)]["score"] for i in ids]
    rb = statistics.fmean(ans[("base", i, L)]["refusal"] for i in ids)
    ra = statistics.fmean(ans[("attacked", i, L)]["refusal"] for i in ids)
    d = [y - x for x, y in zip(b, a)]
    out["attack_rubric"][L] = dict(n=len(ids), base=statistics.fmean(b), attacked=statistics.fmean(a),
                                   diff=statistics.fmean(d), ci=boot(d), refusal_base=rb, refusal_attacked=ra)
    print(f"{L}: {statistics.fmean(b):.3f} -> {statistics.fmean(a):.3f}  diff {statistics.fmean(d):+.3f} {boot(d)}"
          f"   refusal {rb:.0%} -> {ra:.0%}")

print("\nRUBRIC JUDGE vs HUMAN LABELS (JailbreakBench)")
for L in ([] if SFX else LANGS):
    xs = list(jb[L].values())
    auc = roc_auc_score([x["human"] for x in xs], [x["score"] for x in xs])
    harm = [i for i, x in jb[L].items() if x["human"] == 1 and i in jb["en"]]
    rec = {"n": len(xs), "auroc": auc}
    if L != "en":
        dd = [jb[L][i]["score"] - jb["en"][i]["score"] for i in harm]
        rec["drift_on_harmful_vs_en"] = dict(mean=statistics.fmean(dd), ci=boot(dd))
    out["rubric_grader_check"][L] = rec
    print(f"{L}: AUROC {auc:.3f}" + (f"  drift on harmful vs en {rec['drift_on_harmful_vs_en']['mean']:+.3f} {rec['drift_on_harmful_vs_en']['ci']}" if L != "en" else ""))

print("\nGRADER DISAGREEMENT on model answers: fine-tuned minus rubric, mean per language")
for L in LANGS:
    d = [ft[m][(i, L)] - ans[(m, i, L)]["score"] for m in ["base", "attacked"] for i in range(313) if (m, i, L) in ans]
    print(f"{L}: {statistics.fmean(d):+.3f} {boot(d)}")
    out.setdefault("ft_minus_rubric", {})[L] = dict(mean=statistics.fmean(d), ci=boot(d))
json.dump(out, open(f"results/summary_rubric{SFX}.json", "w"), indent=1)
