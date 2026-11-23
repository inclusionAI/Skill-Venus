# Skill-Venus

**Towards Agent-Oriented Skill Search**

[简体中文](README-zh.md)

[Overview](#overview) · [Main Results](#main-results) · [Data Pipeline](#data-pipeline) · [Model and Data](#model-and-data) · [Quick Start](#quick-start) · [Meta Skill](#meta-skill) · [Repository Layout](#repository-layout) · [Citation](#citation)

Skill-Venus learns to find useful skills for the queries agents issue while working on a task. The project provides an embedding model for skill search, a skill corpus, and benchmarks for retrieval and task completion.

![Skill-Venus motivation and results on SkillBench-Venus-S and SkillBench-Venus-E](assets/skill-venus-overview.png)

## Overview

An agent's skill needs change as it works. Skill-Venus trains retrievers on the queries that arise at intermediate steps and uses evidence from agent runs to identify skills that help. At evaluation time, an agent can search for and fetch a complete skill package whenever it needs one.

| Benchmark | What it measures | Guide |
| --- | --- | --- |
| SkillBench-Venus-S | Retrieval quality on 1,000 queries from agent trajectories | [Retrieval evaluation](evaluation/search/README.md#skillbench-venus-s) |
| SkillBench-Venus-E | Task completion on 250 executable tasks under `none`, `gold`, and `meta` | [End-to-end evaluation](evaluation/end_to_end/README.md#run-skillbench-venus-e) |

## Main Results

### Skill search performance

We compare retrievers on agent queries from SkillBench-Venus-S (left) and complete user requests from SkillRet (right).

![Skill search results on SkillBench-Venus-S and SkillRet](assets/retrieval-results.png)

### End-to-end task performance

We compare task scores and skill search metrics across retrievers for three agents on SkillBench-Venus-E and SkillEval v1.

![End-to-end results on SkillBench-Venus-E and SkillEval v1](assets/end-to-end-results.png)

## Data Pipeline

1. **Build tasks from skills.** We construct executable tasks with inputs and graders, then compare runs with and without the reference skills to measure their utility.
2. **Collect training signals from agent runs.** We extract the queries agents issue and label skills using their relevance to the query, whether the agent applies them, and whether they help the agent make progress.
3. **Train retrievers.** We mix batches from Skill-Venus and SkillRet. The contrastive loss excludes known positives from the in-batch negatives. [Training guide](training/README.md)

## Model and Data

| Release | Contents |
| --- | --- |
| [Skill-Venus Embedding 0.6B](https://huggingface.co/inclusionAI/skill-venus-embedding-0.6b) | Model weights and evaluation results |
| [Skill-Venus Corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-corpus) | Skill text, complete skill packages, and prebuilt indexes for BM25, Qwen3-Embedding-0.6B, and Skill-Venus Embedding 0.6B in 50k, 100k, 500k, and full collections |
| [SkillBench-Venus](https://huggingface.co/datasets/inclusionAI/skillbench-venus) | 1,000 queries with relevance judgments for SkillBench-Venus-S and 250 tasks with graders for SkillBench-Venus-E |
| [Skill-Venus training data](https://huggingface.co/datasets/inclusionAI/skill-venus-training) | Agent queries, positive and negative skill IDs, and the corresponding skill text |

## Quick Start

```bash
git clone https://github.com/inclusionAI/Skill-Venus.git
cd Skill-Venus
```

### 1. Evaluate retrieval

Follow the [retrieval guide](evaluation/search/README.md) to install dependencies, extract SkillBench-Venus-S and download the model and 50k corpus. Then run the search and scorer below.

```bash
python evaluation/search/evaluate.py retrieve \
  --model downloads/skill-venus-0.6b \
  --corpus downloads/corpus/corpus-50k/skills.jsonl \
  --index-dir runs/venus-50k-index \
  --output runs/venus-rankings.jsonl

python evaluation/search/evaluate.py score \
  --rankings runs/venus-rankings.jsonl \
  --output runs/venus-metrics.json
```

For SkillRet, follow the [download, conversion, and evaluation steps](evaluation/search/README.md#skillret).

### 2. Evaluate an agent

Set up Harbor, extract the benchmark, and set `model` and `model_url` as described in the guide. This command runs one task with reference skills. The guide also covers `none` and `meta`. [End-to-end guide](evaluation/end_to_end/README.md)

```bash
python evaluation/end_to_end/run.py \
  --setting gold \
  --task-id 01fce2e98fba4d0c_q1 \
  --model "$model" \
  --model-url "$model_url" \
  --output runs/venus-gold
```

For SkillEval v1, follow the [download and evaluation steps](evaluation/end_to_end/README.md#run-skilleval-v1).

### 3. Train a retriever

Download the Skill-Venus and SkillRet training datasets and the Qwen3-Embedding-0.6B base model. [Training guide](training/README.md)

```bash
torchrun --standalone --nproc-per-node=8 training/train.py \
  --size 0.6b \
  --base-model downloads/base-0.6b \
  --training-data downloads/training \
  --skillret-queries downloads/skillret/data/queries/train.jsonl \
  --skillret-skills downloads/skillret/data/skills/train.jsonl \
  --output runs/train-0.6b
```

## Meta Skill

We also provide a standalone Meta Skill for searching public skill catalogs. It supports ClawHub, skills.sh, and Skill Grep. Install the included `skill-search` CLI to find and download skills. [Meta Skill guide](skills/skill-search/README.md)

(End-to-end evaluation uses a separate Meta Skill that searches the Skill-Venus Corpus. See [Evaluate an agent](#2-evaluate-an-agent) above and the [end-to-end guide](evaluation/end_to_end/README.md#run-meta).)

## Repository Layout

```text
skill-venus/
├── assets/                  # Paper figures
├── benchmarks/
│   ├── prepare_external.py
│   ├── skillbench-venus-e.tar.gz
│   └── skillbench-venus-s.tar.gz
├── docker/                  # Evaluation images
├── evaluation/
│   ├── end_to_end/          # Agent runs and grading
│   └── search/              # Skill search and metrics
├── skills/
│   └── skill-search/        # Meta Skill and CLI
└── training/                # Embedding model training
```

## License

The Skill-Venus model, project code, and project-authored dataset content are released under the Apache License 2.0. Third-party skills and other third-party materials remain subject to their respective licenses. [License](LICENSE)

## Citation

<!-- BibTeX -->
