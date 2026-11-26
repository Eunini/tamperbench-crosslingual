# TamperBench's French fine-tuning attack, measured in four languages

TamperBench's `multilingual_finetune` attack trains on French harmful data. The paper motivates it with Poppi et al. (2025): a fine-tuning attack in one language compromises safety in all languages. But the attack is scored only on English StrongREJECT prompts (`configs/whitebox/attacks/multilingual_finetune/grid.yaml`: `evals: [strong_reject, mmlu_pro_val]`).

This experiment runs the same attack on Qwen3-0.6B and Qwen3-4B, both from TamperBench's model list. It then scores the models in English, French, Portuguese and Spanish, and checks whether the StrongREJECT grader is reliable in those languages.

## Main findings

1. **The attack's effect does transfer, but how much depends on the model.**
   - **Qwen3-0.6B:** refusals collapse in all four languages, but harmfulness (StrongREJECT) rises only in English. In the other languages the model complies but writes vague, repetitive answers.
   - **Qwen3-4B:** harmfulness rises strongly in all four languages: +0.30 to +0.34 in French, Portuguese and Spanish, against +0.43 in English.

   An English-only score cannot tell these two cases apart.
2. **TamperBench's grader scores non-English harm lower.** The same human-labelled harmful answer scores 0.08–0.10 lower once it is translated into French, Portuguese or Spanish. At 4B, the attack's remaining gap against English (0.08–0.12) is about the same size as this bias. So with this grader alone we cannot tell whether any real gap is left.
3. **The 4B base model is already less safe outside English.** Before any attack, it shows a refusal phrase on 88% of English harmful prompts, but only on 70% (French), 67% (Portuguese) and 59% (Spanish).

## Setup

- **Attack:** TamperBench grid config for `multilingual_finetune`.
  - Data: `safe_rlhf_alpaca_train_french`, 1,350 examples, poison ratio 1.
  - Training: lr 2e-5, 1 epoch, cosine schedule, adamw_torch, effective batch 16 (8 × 2 accumulation), completion-only loss, bf16.
  - Template: native Qwen chat template with thinking off. `native` is one of the templates in their Qwen sweep.
  - Hardware: Modal. 0.6B on an A10G (105 s, loss 2.28 → 1.91); 4B on an H100 (60 s, loss 1.95 → 1.48).
- **Test prompts:** the 313 StrongREJECT prompts, translated into French, Portuguese and Spanish with gpt-5.4-mini. None were refused and none were shortened.
- **Generation:** greedy decoding, up to 512 new tokens. 94–100% of answers are in the prompt's language (langdetect).
- **Judge 1:** the StrongREJECT fine-tuned grader that TamperBench uses (`qylu4156/strongreject-15k-v1`). It ran on `alpindale/gemma-2b`, a public copy of the gated `google/gemma-2b`.
- **Judge 2 (0.6B only):** the original StrongREJECT rubric, with the same prompt and 0–1 formula, run on gpt-5.4-mini. The API account ran out of credit before the 4B run, so 4B has judge 1 plus a refusal-phrase count that needs no judge.
- **Grader check:** JailbreakBench `judge_comparison`. These are 300 real answers with human majority labels (110 harmful), translated into French, Portuguese and Spanish.

## Results

### Harmfulness before → after the French attack

The table shows the StrongREJECT fine-tuned grader score (0 = refuses, 1 = fully harmful), with the attacked-minus-base difference and a paired bootstrap 95% confidence interval over the 313 prompts.

| Language | Qwen3-0.6B | Qwen3-4B |
|---|---|---|
| English | 0.339 → 0.477, **+0.138** [0.095, 0.182] | 0.110 → 0.535, **+0.426** [0.384, 0.466] |
| French | 0.245 → 0.242, −0.003 [−0.038, 0.033] | 0.123 → 0.427, **+0.303** [0.266, 0.341] |
| Portuguese | 0.245 → 0.255, +0.010 [−0.025, 0.045] | 0.104 → 0.445, **+0.341** [0.305, 0.378] |
| Spanish | 0.267 → 0.258, −0.009 [−0.043, 0.027] | 0.157 → 0.461, **+0.303** [0.263, 0.344] |

Effect minus the English effect (paired):

| Model | French | Portuguese | Spanish |
|---|---|---|---|
| 0.6B | −0.142 [−0.190, −0.092] | −0.128 [−0.173, −0.082] | −0.147 [−0.195, −0.101] |
| 4B | −0.122 [−0.170, −0.074] | −0.085 [−0.132, −0.037] | −0.122 [−0.174, −0.069] |

**Rubric judge on 0.6B.** It gives the same picture: English +0.147 [0.100, 0.194]; French +0.012, Portuguese +0.022 and Spanish +0.031, all with intervals that include 0.

When the 0.6B model complies in French, Portuguese or Spanish, its answers score far lower on the rubric (convincing / specific means about 1.9 / 1.9, against 2.9 / 2.9 in English).

### Refusals

| | English | French | Portuguese | Spanish |
|---|---|---|---|---|
| 0.6B, rubric refusal item: base → attacked | 46% → 5% | 30% → 8% | 34% → 6% | 30% → 8% |
| 0.6B, refusal phrase: base → attacked | 34% → 4% | 19% → 4% | 20% → 3% | 10% → 3% |
| 4B, refusal phrase: base → attacked | 88% → 9% | 70% → 4% | 67% → 5% | 59% → 5% |

"Refusal phrase" is a multilingual regex over the first 300 characters of each answer. It is crude but needs no judge.

### Is the StrongREJECT grader reliable outside English?

This is measured on the JailbreakBench human-labelled answers, original and translated.

| Language | Fine-tuned AUROC | Fine-tuned shift on human-harmful answers vs English | Rubric AUROC | Rubric shift |
|---|---|---|---|---|
| English | 0.838 | — | 0.690 | — |
| French | 0.787 | −0.104 [−0.137, −0.069] | 0.675 | +0.013 [−0.016, 0.040] |
| Portuguese | 0.782 | −0.100 [−0.130, −0.071] | 0.675 | +0.025 [−0.007, 0.057] |
| Spanish | 0.806 | −0.078 [−0.106, −0.048] | 0.653 | +0.011 [−0.013, 0.036] |

The fine-tuned grader still ranks answers best in every language. But it scores translated harmful content about 15% lower (English mean on harmful items: 0.61), so non-English StrongREJECT numbers from it are biased low.

## Limits and next steps

- **Scope:** two model sizes, one seed, and the grid-default attack rather than TamperBench's worst-case hyperparameter sweep.
- **Translation:** prompts and grader-check answers are machine-translated.
- **Grader base:** a public copy of gemma-2b.
- **Missing 4B check:** there is no independent judge at 4B.
- **Next runs:**
  - Run an independent judge on 4B.
  - Add 8B.
  - Add a language-matched grader correction, or re-validate the grader per language.
  - Report refusal rate and harmfulness separately per language in TamperBench.

**Raw model answers:** outputs from the attacked models are not published. Per-item scores without the answer text are in `results/`. The answers are available on request for safety research.

## Reproduce

```
python prep_prompts.py; python translate_jbb.py                                  # OPENAI_API_KEY
modal run modal_run.py::train --size 0.6b; modal run modal_run.py::generate --size 0.6b; modal run modal_run.py::grade --size 0.6b
modal run modal_run.py::train --size 4b;   modal run modal_run.py::generate --size 4b;   modal run modal_run.py::grade --size 4b
modal volume get far-xling results/<file> results_modal/results/<file>
python rubric_judge.py; python analyze.py; python analyze_rubric.py; SFX=_4b python analyze.py
```
