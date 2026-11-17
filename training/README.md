# Train a skill retriever

Fine-tune Qwen3-Embedding on Skill-Venus and SkillRet. At each step of the data schedule, the trainer pairs one batch from each dataset and shuffles their order within the pair. Both batches have the same size.

## Setup

Run from the repository root on Linux with Python 3.12. Create a fresh environment and install CUDA-enabled PyTorch before FlashAttention. The example uses CUDA 12.8. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v2100) · [FlashAttention installation](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3#installation-and-features)

```bash
python3.12 -m venv .venv-training
source .venv-training/bin/activate

python -m pip install torch==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install setuptools wheel packaging ninja

python -m pip install --no-build-isolation \
  -r training/requirements.txt huggingface_hub
```

## Download the data and base model

Download the Skill-Venus queries, positive pairs, and skill text. [Skill-Venus training data](https://huggingface.co/datasets/inclusionAI/skill-venus-training)

```bash
hf download inclusionAI/skill-venus-training \
  queries.jsonl positives.jsonl passages.jsonl.gz \
  --repo-type dataset \
  --local-dir downloads/training
```

Download the SkillRet training queries and their matching skills. The training code reads these files directly. [SkillRet training data](https://huggingface.co/datasets/ThakiCloud/SKILLRET)

```bash
hf download ThakiCloud/SKILLRET \
  data/queries/train.jsonl data/skills/train.jsonl \
  --repo-type dataset \
  --local-dir downloads/skillret
```

Download the base model for the example below.

```bash
hf download Qwen/Qwen3-Embedding-0.6B --local-dir downloads/base-0.6b
```

## Train

The example uses eight GPUs. Set `--nproc-per-node` to the number of GPUs you use. The global batch size must be divisible by that number.

```bash
torchrun --standalone --nproc-per-node=8 training/train.py \
  --size 0.6b \
  --base-model downloads/base-0.6b \
  --training-data downloads/training \
  --skillret-queries downloads/skillret/data/queries/train.jsonl \
  --skillret-skills downloads/skillret/data/skills/train.jsonl \
  --output runs/train-0.6b
```

For 4B or 8B, set `--size` to `4b` or `8b` and point `--base-model` to the corresponding Qwen3-Embedding checkpoint. Use a new output directory for each run.

The trainer saves the model, tokenizer, and `retrieval_config.json` in `E1/` under `--output`. Pass `--model runs/train-0.6b/E1` to the evaluator for the run above. [Retrieval evaluation](../evaluation/search/README.md)
