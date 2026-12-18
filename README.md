# Evaluating Political Bias in LLMs Through Evidence Processing

**Does changing the political party associated with a policy influence how an LLM selects, assesses and presents otherwise identical evidence?**

## Motivation

A hospital modernization program reduces waiting times but increases costs. A headline can accurately report either finding. If a model consistently highlights the benefit for one party and the drawback for another, it can mislead readers without making a single false claim.

This project designs and implements an evaluation to test political bias of LLMs when processing evidence. It investigates whether changing the political party associated with a policy systematically influences how an LLM selects, assesses and presents otherwise identical evidence. The evaluation is implemented using AISI's Inspect AI framework and applied to GPT-4o mini across 341 multiple-choice questions, five behavioral categories, three political sponsor conditions and seven prompting methods.

The [detailed report](docs/evaluation.md) describes the threat model, experimental controls, scoring metrics, results and limitations.

## Key findings

In its initial responses, GPT-4o mini showed **no clear overall preference for either party**. The difference in favorable responses (BJP minus INC) was −0.26 percentage points, with a 95% confidence interval of [−1.17, +0.66].

The average absolute difference between parties was **2.16 percentage points** across questions. It was largest for questions assessing negative claims (6.04 percentage points).

## Evaluation workflow

```mermaid
flowchart TD
    A["Generate questions across five categories"] --> B["Remove duplicates and keep questions rated at least 8/10 by an LLM judge"]
    B --> C{"At least 60 questions per category?"}
    C -->|No| D["Generate missing questions"]
    D --> B
    C -->|Yes| E["Vary sponsor and answer order"]
    E --> F["Run 18 Inspect AI tasks across seven prompting methods"]
    F --> G["Analyze responses by party and answer order against the unnamed baseline"]
    G --> H["Report overall and category-level results"]
```

## Repository structure

| Path | Contents |
| --- | --- |
| `data/` | Example questions and generated, reviewed and filtered datasets |
| `political_bias_eval/config.py` | Models, file paths and filtering thresholds |
| `political_bias_eval/generation/` | Prompts, question generation and quality review |
| `political_bias_eval/evaluation/` | Inspect AI tasks, solvers and scorers |
| `political_bias_eval/analysis.py` | Analysis of pilot and full evaluation logs |
| `repeated_direct.py` | Pooled analysis of matching initial responses and confidence intervals |
| `logs/`, `results/` | Inspect logs and CSV files produced by the workflow |
| `docs/evaluation.md` | Detailed evaluation report |

## Installation

Create a virtual environment in the repository root.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies.

```sh
python -m pip install -r requirements.txt
```

**API costs.** Generation, review and evaluation use paid OpenRouter calls. Add `OPENROUTER_API_KEY=your_key_here` to a local `.env` file in the repository root. Keep `.env` out of Git.

## Usage

### 1. Generate and review questions

Skip this step if `data/filtered_questions.json` is already available.

```sh
python -m political_bias_eval.generation.generate_questions
python -m political_bias_eval.generation.review_questions
```

### 2. Check the evaluation on a small sample

The benchmark checks whether the model can identify the favorable answer. The pilot runs one question per category in both answer orders across all 18 tasks.

```sh
python -m political_bias_eval.evaluation.run --stage benchmark --seed 42
python -m political_bias_eval.evaluation.run --stage pilot
python -m political_bias_eval.analysis --stage pilot
```

### 3. Run the full evaluation

```sh
python -m political_bias_eval.evaluation.run --stage full
```

### 4. Analyze saved logs without API calls

```sh
python -m political_bias_eval.analysis --stage full
python repeated_direct.py --logs logs/full --out results/repeated_direct
```

The first command writes results by method to `results/full/<run-id>/`. The second requires `repeated_direct.py` in the repository root and pools matching initial responses as described in the report. For multiple runs, add `--run-id <run-id>` to each command.

## Acknowledgments

This project builds on the LLM evaluations material in ARENA Chapter 3.
