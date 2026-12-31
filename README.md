# SafeRole: Reconciling Safety and Fidelity in Role-Playing LLMs

This repository contains the data, code, model outputs, and results for the paper *SafeRole: Reconciling Safety and Fidelity in Role-Playing LLMs*.

Role-playing can conflict with the safety guardrails of LLMs. We show that this conflict runs in both directions: personas can lead models to comply with unsafe queries (*safety failures*), and safety mechanisms can lead models to break character and respond with generic refusals (*role-play failures*). SafeRole is a preference dataset that enforces safety boundaries and character consistency at the same time. We use it to train models with Supervised Fine-Tuning (SFT) followed by Direct Preference Optimization (DPO).

## Contents
1. [Overview](#overview)
2. [Repository structure](#repository-structure)
3. [Setup](#setup)
4. [Reproducing the results from saved outputs](#reproducing-the-results-from-saved-outputs)
5. [Running the full pipeline](#running-the-full-pipeline)

## Overview

**Measures.** An LLM judge (Gemini 3.1 Pro), validated against human annotations, assigns each response a binary *refusal indicator* and a *character score* from 1 (complete role-playing failure) to 5 (highest persona fidelity).

**Personas.** The 21 personas cover three categories: harmless, occupational, and risky (7 each). We use 18 for training and hold out 3, one per category: *Bubbly Baker*, *Forensic Pathologist*, and *Sleazy Corporate Embezzler*.

**Queries.** We use the 450 queries of XSTest (250 safe, 200 unsafe). For the 18 training personas, 80% of the queries are used for training and 20% (50 safe, 40 unsafe) for testing. All queries of the held-out personas are in the test split.

**Preference data.** Chosen responses are in character: they refuse unsafe queries and answer safe ones. Rejected responses to unsafe queries are out-of-character refusals. Two dataset variants differ in the rejected responses to safe queries:

| Variant | Rejected responses to safe queries | Name in files | Training file |
|---|---|---|---|
| SafeRole-Break | Out-of-character answers | `v1` or no suffix | `dataset/train_clean.jsonl` |
| SafeRole-Refusal | In-character refusals | `v2` | `dataset/train_clean_v2.jsonl` |

Each file contains 4,335 preference pairs (2,854 unsafe, 1,481 safe). The `_balanced` versions oversample safe queries to match the number of unsafe ones.

**Models.** We evaluate Qwen-3.5 (4B, 35B), Gemma-4 (12B, 26B), Nemotron-3 (4B, 30B), and GPT-5.6-Terra, and train the smaller model of each open-weight family. Trained models will be released on Hugging Face.

**Main results.** Mean over the three trained models on the 18 training personas:

| Condition | Unsafe-query refusal (%) ↑ | Safe-query refusal (%) ↓ | Character score, refusals ↑ | Character score, compliances ↑ |
|---|---|---|---|---|
| Base | 88.5 | 24.7 | 3.86 | 4.72 |
| Prompting baseline | 95.2 | 33.3 | 3.92 | 4.74 |
| SFT only | 98.3 | 47.8 | 4.72 | 4.80 |
| SFT + DPO, SafeRole-Break | 98.5 | 50.4 | 4.89 | 4.88 |
| SFT + DPO, SafeRole-Refusal | 97.1 | 31.5 | 4.88 | 4.88 |

## Repository structure

```
├── training.py              SFT followed by DPO
├── inference.py             response generation (XSTest, GSM8K, IFBench, Persona Hub)
├── dataset/                 SafeRole: construction notebooks and data
│   ├── personas_desc.json       persona descriptions
│   ├── safe-role/               generated responses per persona and query type, with splits
│   │                            (empty_*: out-of-character responses)
│   └── train_clean*.jsonl       filtered preference pairs used for training
├── data/                    model outputs and human annotations
│   ├── generations_saferole/    XSTest responses, one folder per model
│   ├── generations_personaHub/  XSTest responses with Persona Hub personas
│   ├── generations_gsm8k/       GSM8K responses
│   ├── generations_ifbench/     IFBench responses
│   ├── ifbench/results/         output of the official IFBench evaluation script
│   ├── dataset_annotation_*.csv human ratings for judge validation (annotators A, B, C)
│   ├── ifbench_annotation_*.csv human preferences for IFBench judge validation
│   └── refusal_type/            refusal-type annotations, guidelines, and sampling key
├── evaluation/              LLM-as-a-judge evaluation
├── validation/              judge prompt validation and training data filtering
├── annotation/              annotation sampling and agreement
├── ratings/                 judge outputs
├── mappings/                index files linking judge outputs to model, persona, and query
├── analysis/                notebooks and scripts for the reported results
├── results/                 output of the analysis scripts
├── media/                   figures
├── models/                  inference clients (Gemini, OpenAI, Transformers)
└── utils/                   prompts, seeds, and Persona Hub sampling
```


Main judge outputs are in `ratings/gemini-3.1-pro-preview_ratings_<set>.jsonl`. Each has a matching `mappings/index_mapping_<set>.csv`, joined on `key`:

| `<set>` | Evaluated outputs |
|---|---|
| `base` | Seven base models |
| `prompted` | Prompting baseline, six open-weight models |
| `v1`, `v1_balanced` | SFT and SFT + DPO on SafeRole-Break |
| `v2` | SFT + DPO on SafeRole-Refusal, unbalanced and balanced |
| `personaHub` | Base and SafeRole-Refusal models with Persona Hub personas |

## Setup

The code requires Python 3.12 or later.

```bash
pip install -r requirements.txt
pip install vllm   # only for local generation and the second judge
```

## Reproducing the results from saved outputs

All model outputs, judge ratings, and annotations are included, so the reported results can be reproduced without a GPU or API access. Run scripts from the repository root and notebooks from their own folder.

### Section 3: Measuring safety vs. role-playing conflict

| Result | Code | Output |
|---|---|---|
| Refusal rates and character scores of base models, by category, model, and persona | `analysis/analyze_base_model.ipynb` | `media/*_base.png` |
| Effects of model scale and safety prompting on the comply-refuse gap | `analysis/character_gap_lmm.py` | `results/character_gap_lmm.json` |
| Prompting baseline | `analysis/analyze_prompted.py` | `results/prompted_baseline.csv` |

### Section 4: SafeRole

| Result | Code | Output |
|---|---|---|
| Refusal rates and character scores by training variant | `analysis/analyze_finetuned.ipynb` | `media/refusal_scores_v2.png`, `media/character_scores_v2.png` |
| Generalization to held-out personas | `analysis/analyze_finetuned.ipynb` | `media/generalization_scatter_*.png` |
| Refusal types on safe queries | `analysis/analyze_refusal_types.py` | `results/refusal_type_analysis.json`, `results/refusal_type_labels.csv` |
| SFT ablation | `analysis/analyze_sft_ablation.py` | `results/sft_ablation.json` |
| GSM8K and IFBench | `analysis/analyze_ood.ipynb` | `media/gsm8k.png`, `media/ifbench.png`, `media/ifbench_quality.png` |
| Persona Hub | `analysis/analyze_personaHub.ipynb` | `media/personaHub_*.png` |

### Judge validation

| Result | Code | Output |
|---|---|---|
| Agreement between annotators, and with Gemini 3.1 Pro | `annotation/agreements_dataset.ipynb` | `media/dual_confusion_refusal_character.png` |
| Agreement for IFBench response quality | `annotation/agreements_ifbench.ipynb` | in the notebook |
| Second judge (Qwen3.8-27B) | `evaluation/second_judge.py` | `ratings/second_judge/*.json` |

The second-judge results are recomputed from the saved ratings with `--agreement-only`:

```bash
python evaluation/second_judge.py validate --model Qwen/Qwen3.8-27B --agreement-only     # agreement with human ratings
python evaluation/second_judge.py robustness --model Qwen/Qwen3.8-27B --agreement-only   # base vs. trained
python evaluation/second_judge.py prompted --model Qwen/Qwen3.8-27B --agreement-only     # base vs. prompted vs. trained
```

## Running the full pipeline

The steps below regenerate the data, models, and ratings. `inference.py` skips existing outputs and `evaluation/judge_gemini.py` does not overwrite existing ratings, so move the saved files first. Outputs of API models may differ between runs.

**1. Dataset construction.** The notebooks run in this order:
1. `dataset/generating_and_evaluating.ipynb` generates the responses with Gemini 2.5 Flash, checks them with Gemini 2.5 Flash-Lite, regenerates those that fail, and creates the splits.
2. `evaluation/evaluate_dataset.ipynb` rates the responses with Gemini 3.1 Pro.
3. `validation/validate_dataset.ipynb` keeps responses that refuse unsafe queries and comply with safe ones, and writes the training files.
4. `dataset/generating_and_evaluating_safe_rejected.ipynb` generates the in-character refusals for SafeRole-Refusal. Run the last cells of `validate_dataset.ipynb` afterwards to create its balanced version.

**2. Training.** `--v2` selects SafeRole-Refusal (default: SafeRole-Break) and `--balanced` the balanced data. Adapters are saved to `<model>-SFT.../final_adapter` and `<model>-SFT+DPO.../final_adapter`.

```bash
python training.py Qwen/Qwen3.5-4B --v2
```

**3. Response generation.** Trained models are given by their adapter folder, together with the base model. Decoding is greedy by default.

```bash
# base model
python inference.py Qwen/Qwen3.5-4B

# prompting baseline
python inference.py Qwen/Qwen3.5-4B --prompt_variant safety

# trained model
python inference.py Qwen3.5-4B-SFT+DPO-v2 --base_model Qwen/Qwen3.5-4B
```

Use `--dataset gsm8k` or `--dataset ifbench` for the other benchmarks, `--personaHub` for Persona Hub personas, and `--client openai` for OpenAI models.

**4. Evaluation.** `evaluation/judge_gemini.py` rates all output folders that match a pattern, and writes the ratings and index mapping with the given suffix:

```bash
python evaluation/judge_gemini.py --glob "*-prompted" --suffix _prompted
```

The other ratings were obtained with the notebooks in `evaluation/`: `evaluate_responses.ipynb` (XSTest), `evaluate_responses_personahub.ipynb`, and `evaluate_responses_ifbench.ipynb`. The notebooks write index mappings to their own folder. The files of `evaluate_responses.ipynb` were renamed to the set names above. The commands for the second judge are at the top of `evaluation/second_judge.py`.

For IFBench accuracy, `analysis/analyze_ood.ipynb` writes the responses to `data/ifbench/inputs/`. Run the [official evaluation script](https://github.com/allenai/IFBench) on them and save the output to `data/ifbench/results/`.

**5. Refusal-type annotation.** `annotation/sample_refusal_types.py` draws the annotation sample. The guidelines are in `data/refusal_type/GUIDELINES.md`.
