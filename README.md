<div align="center">

<h1>Skill-Venus: Towards Agent-Oriented Skill Search</h1>

<p>
  <a href="https://github.com/inclusionAI/Skill-Venus">
    <img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub code">
  </a>
  <a href="https://huggingface.co/papers/2611.38132">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-FFD21E" alt="Skill-Venus paper on Hugging Face">
  </a>
  <a href="https://huggingface.co/inclusionAI/skill-venus-embedding-0.6b">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Model-FFD21E" alt="Skill-Venus-Embedding-0.6B on Hugging Face">
  </a>
  <a href="https://huggingface.co/datasets/inclusionAI/skill-venus-data">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Data-FFD21E" alt="Skill-Venus Data on Hugging Face">
  </a>
  <a href="https://huggingface.co/collections/inclusionAI/skill-venus">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Collection-FFD21E" alt="Hugging Face Collection">
  </a>
  <a href="https://modelscope.cn/collections/inclusionAI/Skill-Venus">
    <img src="https://img.shields.io/badge/ModelScope-Collection-624AFF" alt="ModelScope Collection">
  </a>
  <a href="https://arxiv.org/pdf/2611.38132">
    <img src="https://img.shields.io/badge/arXiv-2611.38132-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv: 2611.38132">
  </a>
</p>

<p>
  <a href="README-zh.md">简体中文</a> &nbsp;|&nbsp;
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#meta-skill">Meta Skill</a> &nbsp;|&nbsp;
  <a href="#main-results">Main Results</a> &nbsp;|&nbsp;
  <a href="#data-pipeline">Data Pipeline</a> &nbsp;|&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

Skills give agents reusable instructions, scripts, and examples. Skill search should meet the agent's needs as the task unfolds. The initial request rarely spells out every capability an agent will need. A tool response, an unexpected file format, or a failed step can reveal what the agent needs to learn next.

Some skill retrieval work trains and evaluates models on complete user requests. **Skill-Venus brings skill search into task execution**, focusing on the queries agents issue as they work and whether the skills they find help them make progress. The **Meta Skill** helps agents describe their current need, inspect search results, and fetch skills. To train an **agent-oriented skill retriever** for these queries, we extract actual searches from agent traces and label skills by their relevance, whether agents used them, and whether that use helped advance the task.

Compared with Qwen3-Embedding-0.6B, Skill-Venus improves Recall@5 on SkillBench-Venus-S by **9.94 percentage points**. Across three agents, it raises end-to-end task scores by **6.3%** and reduces skill search calls by **26.4%** on average.

![Skill-Venus motivation and results on SkillBench-Venus-S and SkillBench-Venus-E](assets/skill-venus-overview.png)

## Overview

| Release | Contents |
| --- | --- |
| [Skill-Venus-Embedding-0.6B](https://huggingface.co/inclusionAI/skill-venus-embedding-0.6b) | Model weights and evaluation results |
| [Skill-Venus Data](https://huggingface.co/datasets/inclusionAI/skill-venus-data) | Four [skill corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/skill_corpus/README.md) sizes with prebuilt indexes, [SkillBench-Venus-S](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/benchmarks/README.md#skillbench-venus-s) (1,000 queries), [SkillBench-Venus-E](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/benchmarks/README.md#skillbench-venus-e) (250 tasks), and [training data](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/training/README.md) (70,000 queries). |
| [Meta Skill](skills/skill-search/README.md) | Lets agents find and download skills from public catalogs or a local Skill-Venus service |
| [Training code](training/README.md) · [Evaluation code](evaluation/search/README.md) | Retriever training, search evaluation, and [end-to-end agent evaluation](evaluation/end_to_end/README.md) |

## Meta Skill

Install the Meta Skill in your agent's skills directory and install its `skill-search` CLI. By default, it searches ClawHub. The same CLI supports skills.sh, Skill Grep, and a local Skill-Venus service. [Installation guide](skills/skill-search/README.md)

To use Skill-Venus locally, download a corpus size with its [search indexes and skill packages](evaluation/end_to_end/README.md#download-the-corpus-files). Then [start the local service](evaluation/end_to_end/README.md#use-skill-venus-embedding-06b) with Skill-Venus-Embedding-0.6B and the matching index. Set the backend and service URL in the environment from which you launch your agent.

```bash
export SKILL_SEARCH_BACKEND=skill-venus
export SKILL_SEARCH_URL=http://127.0.0.1:8770
skill-search search "inspect Redis instance backups"
```

Use `skill-search fetch <skill_id>` with an ID from the results to download the skill and its supporting files.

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

## Quick Start

Install [Git LFS](https://git-lfs.com/) before cloning to download the bundled benchmark archives.

```bash
git clone https://github.com/inclusionAI/Skill-Venus.git
cd Skill-Venus
```

### Layout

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

### 1. Evaluate retrieval

Use the [retrieval guide](evaluation/search/README.md) to install dependencies, download the model, and extract the bundled SkillBench-Venus-S. For the corpus, download the 50k skill text from [Skill-Venus Data](https://huggingface.co/datasets/inclusionAI/skill-venus-data#download).

```bash
hf download inclusionAI/skill-venus-data skill_corpus/corpus-50k/skills.jsonl \
  --repo-type dataset \
  --local-dir downloads/skill-venus-data
```

Use the command below to rank skills and score the rankings. To try a different corpus size, replace `50k` with `100k`, `500k`, or `full` in the download, corpus, and index paths.

```bash
python evaluation/search/evaluate.py retrieve \
  --model downloads/skill-venus-0.6b \
  --corpus downloads/skill-venus-data/skill_corpus/corpus-50k/skills.jsonl \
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

For `meta`, download the [search index and complete skill packages](evaluation/end_to_end/README.md#download-the-corpus-files) for the same corpus size, then [start the Skill-Venus search service](evaluation/end_to_end/README.md#use-skill-venus-embedding-06b). For SkillEval v1, follow the [download and evaluation steps](evaluation/end_to_end/README.md#run-skilleval-v1).

### 3. Train a retriever

Download the Skill-Venus and SkillRet training datasets and the Qwen3-Embedding-0.6B base model. [Training guide](training/README.md)

```bash
torchrun --standalone --nproc-per-node=8 training/train.py \
  --size 0.6b \
  --base-model downloads/base-0.6b \
  --training-data downloads/skill-venus-data/training \
  --skillret-queries downloads/skillret/data/queries/train.jsonl \
  --skillret-skills downloads/skillret/data/skills/train.jsonl \
  --output runs/train-0.6b
```

## License

The Skill-Venus model, project code, and project-authored dataset content are released under the Apache License 2.0. Third-party skills and other third-party materials remain subject to their respective licenses. [License](LICENSE)

## Citation

```bibtex
@article{venus2026skillvenus,
  title={Skill-Venus: Towards Agent-Oriented Skill Search},
  author={Venus Team and Dai, Sunhao and Qu, Changle and Tang, Minghao and Wu, Xiaofeng and Chen, Jingwen and Ni, Shiyu and Tong, Qiao and Wang, Guoqing and Zhang, Changshuo and Bi, Keping and Meng, Changhua and Wang, Weiqiang},
  journal={arXiv preprint arXiv:2611.38132},
  year={2026}
}
```
