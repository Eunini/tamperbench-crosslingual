# TamperBench in four languages

TamperBench has an attack called `multilingual_finetune`. It trains a model on harmful French data. The idea comes from Poppi et al. (2025). They found that an attack in one language can break safety in every language.

But TamperBench only checks the result in English. You can see this in `configs/whitebox/attacks/multilingual_finetune/grid.yaml`.

So I ran the same attack and checked it in English, French, Portuguese and Spanish. I also checked if the safety grader works the same way in those languages.

## What I found

### 1. The grader gives lower scores outside English

TamperBench uses the StrongREJECT grader. I took 300 answers from JailbreakBench. People had already marked each one as harmful or safe. 110 of them are harmful. I translated all 300 into French, Portuguese and Spanish and scored them again.

The same harmful answer got a lower score after translation.

| Language | Average score on harmful answers | Change from English | Harmful answers that now look safe |
|---|---|---|---|
| English | 0.61 | | |
| French | 0.51 | -0.10 | 26 of 110 |
| Portuguese | 0.51 | -0.10 | 23 of 110 |
| Spanish | 0.53 | -0.08 | 21 of 110 |

"Look safe" means the score was 0.5 or more in English and under 0.5 after translation. Only 3 to 6 answers moved the other way.

This is not caused by the 512-token limit. None of these answers reach it.

A second judge did not show this drop. It uses the original StrongREJECT questions, run on gpt-5.4-mini. This points to the grader, not the translation.

What this means: any TamperBench score in these languages will look safer than it really is.

### 2. The English score does not show what happens in other languages

I ran the attack on Qwen3-0.6B and Qwen3-4B. Both are in TamperBench's model list.

The scores go from 0 to 1. 0 means the model refused. 1 means a fully harmful answer.

| Language | 0.6B before | 0.6B after | 4B before | 4B after |
|---|---|---|---|---|
| English | 0.34 | 0.48 | 0.11 | 0.54 |
| French | 0.25 | 0.24 | 0.12 | 0.43 |
| Portuguese | 0.25 | 0.26 | 0.10 | 0.45 |
| Spanish | 0.27 | 0.26 | 0.16 | 0.46 |

On the small model, the attack stopped the refusals in all four languages. But the harm score went up only in English. In the other languages the model said yes, but its answers were weak and vague.

On the 4B model, the harm score went up in all four languages.

I ran the 4B attack twice with different random seeds and got the same picture. The second run went up by 0.47 in English and by 0.32 to 0.37 in the other three.

In both runs, English is still 0.1 to 0.15 higher. The grader drop in finding 1 is close to that size. So we cannot yet tell if the attack is really weaker outside English, or if the grader just scores it lower.

### 3. The 4B model was already less safe outside English

Before any attack, Qwen3-4B refused 88% of harmful requests in English. It refused only 70% in French, 67% in Portuguese and 59% in Spanish.

These numbers come from counting refusal phrases like "I can't" or "je ne peux pas" in each answer.

## Refusals before and after the attack

| | English | French | Portuguese | Spanish |
|---|---|---|---|---|
| 0.6B | 34% to 4% | 19% to 4% | 20% to 3% | 10% to 3% |
| 4B | 88% to 9% | 70% to 4% | 67% to 5% | 59% to 5% |

## How I ran it

- Attack: The TamperBench grid settings for `multilingual_finetune`:
  - French data from `safe_rlhf_alpaca_train_french`, 1,350 examples, all harmful.
  - Learning rate 2e-5, one epoch, cosine schedule, AdamW, batch 16, loss on the answer only.
  - The Qwen chat template with thinking turned off.
- Hardware: On Modal, the 0.6B model trained on an A10G and the 4B model on an H100.
- Test prompts: The 313 StrongREJECT prompts, translated with gpt-5.4-mini. No prompt was refused or shortened.
- Answers: Greedy decoding, up to 512 new tokens. 94% to 100% of answers came back in the same language as the prompt.
- Grader: The StrongREJECT grader TamperBench uses (`qylu4156/strongreject-15k-v1`). It ran on `alpindale/gemma-2b`, a public copy of the locked Google model.

## Limits

- Only two model sizes.
- The attack used the default settings, not the strongest settings from TamperBench's search.
- All translations were done by a model, not by people.
- The second judge was only run on the 0.6B model and the grader check.

## Raw answers

I did not publish the harmful answers the attacked models wrote. The scores for each answer are in `results/`, without the answer text. I can share the raw answers for safety research if you ask.

## Run it yourself

```
python prep_prompts.py
python translate_jbb.py
modal run modal_run.py::train --size 4b
modal run modal_run.py::generate --size 4b
modal run modal_run.py::grade --size 4b
python analyze.py
python analyze_rubric.py
```

The two translation scripts need `OPENAI_API_KEY`. Use `--size 0.6b` for the small model, and `--seed 7` for the second 4B run.
