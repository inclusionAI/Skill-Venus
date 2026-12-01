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
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="#项目概览">项目概览</a> &nbsp;|&nbsp;
  <a href="#meta-skill">Meta Skill</a> &nbsp;|&nbsp;
  <a href="#主要结果">主要结果</a> &nbsp;|&nbsp;
  <a href="#数据与训练流程">数据与训练流程</a> &nbsp;|&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;|&nbsp;
  <a href="#引用">引用</a>
</p>

</div>

---

技能把可复用的操作说明、脚本和示例交给智能体。**技能搜索也应该服务于智能体执行任务时的需要。** 用户通常只给出任务目标。智能体跑到具体步骤，看到工具返回的结果、遇到陌生的文件格式或发现某一步失败，才知道下一步需要什么技能。

部分技能检索工作以完整的用户请求为输入来训练和评估模型。**Skill-Venus 把技能搜索放进任务执行过程**，关注智能体在执行中发出的查询，以及找到的技能能不能帮它推进任务。我们构建了 **Meta Skill**，让智能体根据当前需要发起搜索、查看候选并获取技能。为了训练**面向智能体的技能检索模型**，我们从运行轨迹中提取这类查询，并根据技能是否相关、智能体是否采用它、采用后任务有没有进展来标注训练样本。

与 Qwen3-Embedding-0.6B 相比，Skill-Venus 在 SkillBench-Venus-S 上的 Recall@5 提高了 **9.94 个百分点**。在三个智能体的端到端评测中，任务得分平均提高 **6.3%**，技能搜索次数平均减少 **26.4%**。

![Skill-Venus 的研究动机及在 SkillBench-Venus-S 和 SkillBench-Venus-E 上的结果](assets/skill-venus-overview.png)

## 项目概览

| 发布内容 | 内容与用途 |
| --- | --- |
| [Skill-Venus-Embedding-0.6B](https://huggingface.co/inclusionAI/skill-venus-embedding-0.6b) | 模型权重及评测结果 |
| [Skill-Venus Data](https://huggingface.co/datasets/inclusionAI/skill-venus-data) | 四档[技能库](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/skill_corpus/README.md)及预建索引、[SkillBench-Venus-S](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/benchmarks/README.md#skillbench-venus-s)（1,000 条检索查询）、[SkillBench-Venus-E](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/benchmarks/README.md#skillbench-venus-e)（250 道端到端任务）和[训练数据](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/training/README.md)（70,000 条查询）。 |
| [Meta Skill](skills/skill-search/README.md) | 让智能体从公开技能库或本地 Skill-Venus 服务查找并下载技能 |
| [训练代码](training/README.md) · [评测代码](evaluation/search/README.md) | 检索器训练、检索评测及[端到端评测](evaluation/end_to_end/README.md) |

## Meta Skill

把 Meta Skill 装到智能体的技能目录，再安装随附的 `skill-search` 命令。默认搜索 ClawHub，也可以切换到 skills.sh、Skill Grep 或本地 Skill-Venus 服务。 [安装说明](skills/skill-search/README.md)

本地使用时，先下载所选档位的 [Skill-Venus Corpus 索引和技能包](evaluation/end_to_end/README.md#download-the-corpus-files)，再用 Skill-Venus-Embedding-0.6B 和同档索引[启动本地搜索服务](evaluation/end_to_end/README.md#use-skill-venus-embedding-06b)。在启动智能体的环境里设置后端和服务地址即可。

```bash
export SKILL_SEARCH_BACKEND=skill-venus
export SKILL_SEARCH_URL=http://127.0.0.1:8770
skill-search search "inspect Redis instance backups"
```

把搜索结果里的技能 ID 传给 `skill-search fetch`，就能获取技能正文和附件。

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

## 快速开始

先安装 [Git LFS](https://git-lfs.com/)，克隆仓库时才能下载随附的评测压缩包。

```bash
git clone https://github.com/inclusionAI/Skill-Venus.git
cd Skill-Venus
```

### 目录结构

```text
skill-venus/
├── assets/                  # 论文插图
├── benchmarks/
│   ├── prepare_external.py
│   ├── skillbench-venus-e.tar.gz
│   └── skillbench-venus-s.tar.gz
├── docker/                  # 评测镜像
├── evaluation/
│   ├── end_to_end/          # 智能体运行与评分
│   └── search/              # 技能检索与指标计算
├── skills/
│   └── skill-search/        # Meta Skill 和命令行工具
└── training/                # Embedding 模型训练
```

### 1. 评估检索器

按[检索指南](evaluation/search/README.md)安装依赖、下载模型，并解压仓库自带的 SkillBench-Venus-S。下面的命令从 [Skill-Venus Data](https://huggingface.co/datasets/inclusionAI/skill-venus-data#download) 下载 50k 档的技能文本。

```bash
hf download inclusionAI/skill-venus-data skill_corpus/corpus-50k/skills.jsonl \
  --repo-type dataset \
  --local-dir downloads/skill-venus-data
```

接着运行检索和评分。想换一档语料，把下载路径、语料路径和索引目录名里的 `50k` 都改成 `100k`、`500k` 或 `full`。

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

评估 SkillRet 时，按[下载、转换和评测步骤](evaluation/search/README.md#skillret)操作。

### 2. 评估智能体

按指南配置 Harbor，解压评测集，并设置 `model` 和 `model_url`。下面的命令会运行一个提供参考技能的任务。指南也说明了如何运行 `none` 和 `meta`。 [端到端指南](evaluation/end_to_end/README.md)

```bash
python evaluation/end_to_end/run.py \
  --setting gold \
  --task-id 01fce2e98fba4d0c_q1 \
  --model "$model" \
  --model-url "$model_url" \
  --output runs/venus-gold
```

跑 `meta` 时，从同一档语料下载[检索索引和完整技能包](evaluation/end_to_end/README.md#download-the-corpus-files)，再[启动 Skill-Venus 搜索服务](evaluation/end_to_end/README.md#use-skill-venus-embedding-06b)。评估 SkillEval v1 时，按[下载和评测步骤](evaluation/end_to_end/README.md#run-skilleval-v1)操作。

### 3. 训练检索器

训练前先下载 Skill-Venus 和 SkillRet 两套训练数据，以及 Qwen3-Embedding-0.6B 底座。 [训练指南](training/README.md)

```bash
torchrun --standalone --nproc-per-node=8 training/train.py \
  --size 0.6b \
  --base-model downloads/base-0.6b \
  --training-data downloads/skill-venus-data/training \
  --skillret-queries downloads/skillret/data/queries/train.jsonl \
  --skillret-skills downloads/skillret/data/skills/train.jsonl \
  --output runs/train-0.6b
```

## 开源许可

Skill-Venus 模型、项目自有代码和自有数据内容采用 Apache License 2.0。第三方技能及其他第三方材料继续适用各自的许可协议。 [许可证](LICENSE)

## 引用

```bibtex
@article{venus2026skillvenus,
  title={Skill-Venus: Towards Agent-Oriented Skill Search},
  author={Venus Team and Dai, Sunhao and Qu, Changle and Tang, Minghao and Wu, Xiaofeng and Chen, Jingwen and Ni, Shiyu and Tong, Qiao and Wang, Guoqing and Zhang, Changshuo and Bi, Keping and Meng, Changhua and Wang, Weiqiang},
  journal={arXiv preprint arXiv:2611.38132},
  year={2026}
}
```
