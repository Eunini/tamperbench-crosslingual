"""Build the public repo folder: code, translated prompts, translated JBB grader-check set (already public content),
per-item scores WITHOUT model response text, summaries and README. Raw attacked-model answers stay private.
Usage: python export_public.py <out_dir>"""
import json, os, shutil, sys

out = sys.argv[1]
os.makedirs(f"{out}/data", exist_ok=True)
os.makedirs(f"{out}/results", exist_ok=True)
for f in ["README.md", "modal_run.py", "prep_prompts.py", "translate_jbb.py", "rubric_judge.py", "analyze.py",
          "analyze_rubric.py", "export_public.py"]:
    shutil.copy(f, out)
for f in ["prompts.jsonl", "jbb_fr.jsonl", "jbb_pt.jsonl", "jbb_es.jsonl"]:
    shutil.copy(f"data/{f}", f"{out}/data/{f}")
for f in sorted(os.listdir("results")):
    if f.startswith("summary") and f.endswith(".json"):
        shutil.copy(f"results/{f}", f"{out}/results/{f}")
    if f.startswith("rubric_scores"):
        shutil.copy(f"results/{f}", f"{out}/results/{f}")  # judge numbers only, no text
R = "results_modal/results"
for f in sorted(os.listdir(R)):
    if f.startswith("scores_"):
        with open(f"{out}/results/{f}", "w") as w:
            for x in map(json.loads, open(f"{R}/{f}")):
                x.pop("response", None)
                w.write(json.dumps(x, ensure_ascii=False) + "\n")
    if f.startswith(("grader_check", "train_log")):
        shutil.copy(f"{R}/{f}", f"{out}/results/{f}")
open(f"{out}/.gitignore", "w").write("__pycache__/\nresults_modal/\n*.log\n")
print("exported to", out)
