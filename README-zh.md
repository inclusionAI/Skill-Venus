# Skill-Venus

**面向智能体的技能搜索**

[English](README.md)

[项目概览](#项目概览) · [主要结果](#主要结果) · [数据与训练流程](#数据与训练流程) · [模型和数据](#模型和数据) · [快速开始](#快速开始) · [Meta Skill](#meta-skill) · [目录结构](#目录结构) · [引用](#引用)

Skill-Venus 根据智能体在执行任务时发出的搜索请求，查找能用得上的技能。项目提供 embedding 模型、技能库和评测数据，可分别评估技能检索和任务完成情况。

![Skill-Venus 的研究动机及在 SkillBench-Venus-S 和 SkillBench-Venus-E 上的结果](assets/skill-venus-overview.png)

## 项目概览

智能体在任务的不同阶段需要不同的技能。Skill-Venus 用智能体在执行过程中发出的搜索请求训练检索器，并根据运行记录判断哪些技能帮得上忙。评测时，智能体可以在需要时搜索并获取完整的技能包。

| 评测集 | 评测内容 | 使用指南 |
| --- | --- | --- |
| SkillBench-Venus-S | 用智能体运行记录中的 1,000 条搜索请求评估技能检索效果 | [检索评测](evaluation/search/README.md#skillbench-venus-s) |
| SkillBench-Venus-E | 用 250 个可执行任务，评估智能体在 `none`、`gold`、`meta` 三种设置下的任务完成情况 | [端到端评测](evaluation/end_to_end/README.md#run-skillbench-venus-e) |

## 主要结果

### 技能检索表现

左图比较各检索器在 SkillBench-Venus-S 上的表现，输入是智能体执行任务时发出的搜索请求。右图是 SkillRet 的结果，输入是用户的完整任务请求。

![SkillBench-Venus-S 和 SkillRet 的技能检索结果](assets/retrieval-results.png)

### 端到端任务表现

我们在 SkillBench-Venus-E 和 SkillEval v1 上比较了三个智能体使用不同检索器时的任务得分和技能检索指标。

![SkillBench-Venus-E 和 SkillEval v1 的端到端评测结果](assets/end-to-end-results.png)

## 数据与训练流程

1. **根据技能构建任务。** 为任务准备输入和评分程序，比较智能体在有无参考技能时的表现，判断技能能否帮助完成任务。
2. **从运行记录中收集训练数据。** 提取智能体发出的搜索请求，再根据技能与请求是否相关、智能体是否用到了技能，以及技能有没有推动任务进展进行标注。
3. **训练检索器。** 混合使用 Skill-Venus 和 SkillRet 的训练批次。计算对比损失时，将已知正例从批内负例中排除。 [训练指南](training/README.md)

## 模型和数据

| 发布内容 | 包含文件 |
| --- | --- |
| Skill-Venus Embedding | [0.6B](https://huggingface.co/inclusionAI/skill-venus-embedding-0.6b)、[4B](https://huggingface.co/inclusionAI/skill-venus-embedding-4b) 和 [8B](https://huggingface.co/inclusionAI/skill-venus-embedding-8b) 模型权重及评测结果 |
| [Skill-Venus Corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-corpus) | 四档技能库（50k、100k、500k 和全量），提供技能文本、完整技能包以及 BM25 和 Qwen3 索引 |
| [SkillBench-Venus](https://huggingface.co/datasets/inclusionAI/skillbench-venus) | SkillBench-Venus-S 的 1,000 条搜索请求及相关性标注，以及 SkillBench-Venus-E 的 250 个任务和评分程序 |
| [Skill-Venus 训练数据](https://huggingface.co/datasets/inclusionAI/skill-venus-training) | 智能体搜索请求、正负例技能 ID 及对应的技能文本 |

## 快速开始

```bash
git clone https://github.com/inclusionAI/Skill-Venus.git
cd Skill-Venus
```

### 1. 评估检索器

按指南解压 SkillBench-Venus-S，下载模型和 50k 技能库，再运行下面的检索和评分命令。 [检索指南](evaluation/search/README.md#skillbench-venus-s)

```bash
python evaluation/search/evaluate.py retrieve \
  --model downloads/skill-venus-0.6b --corpus downloads/corpus/corpus-50k/skills.jsonl \
  --index-dir runs/venus-50k-index --output runs/venus-rankings.jsonl
python evaluation/search/evaluate.py score \
  --rankings runs/venus-rankings.jsonl --output runs/venus-metrics.json
```

### 2. 评估智能体

按指南配置 Harbor，解压评测集，并设置 `model` 和 `model_url`。下面的命令会运行一个提供参考技能的任务。指南也说明了如何运行 `none`、`meta` 和 SkillEval v1。 [端到端指南](evaluation/end_to_end/README.md)

```bash
python evaluation/end_to_end/run.py --setting gold --task-id 01fce2e98fba4d0c_q1 \
  --model "$model" --model-url "$model_url" --output runs/venus-gold
```

### 3. 训练检索器

训练前先下载 Skill-Venus 和 SkillRet 两套训练数据以及基础模型。指南涵盖 0.6B、4B 和 8B 三档模型。 [训练指南](training/README.md)

```bash
torchrun --standalone --nproc-per-node=8 training/train.py \
  --size 0.6b --base-model downloads/base-0.6b --training-data downloads/training \
  --skillret-queries downloads/skillret/data/queries/train.jsonl \
  --skillret-skills downloads/skillret/data/skills/train.jsonl --output runs/train-0.6b
```

## Meta Skill

我们也提供了一个可单独使用的 Meta Skill，用来搜索公开技能库，支持 ClawHub、skills.sh 和 Skill Grep。安装随附的 `skill-search` 命令后，就可以搜索和下载技能。 [Meta Skill 使用说明](skills/skill-search/README.md)

（端到端评测使用评测集自带的 Meta Skill，搜索的是 Skill-Venus 技能库。运行方法见上面的[评估智能体](#2-评估智能体)和[端到端评测指南](evaluation/end_to_end/README.md#run-meta-with-bm25)。）

## 目录结构

```text
assets/            论文概览图和结果图
benchmarks/        评测集压缩包
skills/
  skill-search/    Meta Skill 和命令行工具
training/          检索器训练
evaluation/
  search/          技能检索和指标计算
  end_to_end/      智能体运行、技能搜索和下载、评分
docker/            智能体、评分和网络控制镜像
```

评测指南里有各压缩包的解压命令。

| 压缩包 | 评测集 |
| --- | --- |
| [skillbench-venus-s.tar.gz](benchmarks/skillbench-venus-s.tar.gz) | SkillBench-Venus-S |
| [skillbench-venus-e.tar.gz](benchmarks/skillbench-venus-e.tar.gz) | SkillBench-Venus-E |
| [skillret.tar.gz](benchmarks/skillret.tar.gz) | SkillRet 测试集 |
| [skilleval-v1.tar.gz](benchmarks/skilleval-v1.tar.gz) | SkillEval v1 |

## 引用

<!-- BibTeX -->
