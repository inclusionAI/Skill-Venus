# Retrieval evaluation

Compare retrievers on SkillBench-Venus-S or SkillRet. For each query, the evaluator ranks skills and scores the ranking against the relevance judgments.

## Setup

Run from the repository root. Install the evaluator and the Hugging Face CLI.

```bash
python -m pip install -r evaluation/search/requirements.txt huggingface_hub
```

Download the Skill-Venus Embedding 0.6B model.

```bash
model=downloads/skill-venus-0.6b

hf download inclusionAI/skill-venus-embedding-0.6b --local-dir "$model"
```

The commands below use a GPU. Add `--device cpu` to `retrieve` to use CPU. Set `--model` to the downloaded model or a [checkpoint you trained](../../training/README.md).

## SkillBench-Venus-S

Extract the benchmark and download the skill text. Choose `50k`, `100k`, `500k`, or `full`. [Skill-Venus Corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/skill_corpus/README.md)

```bash
tar -xzf benchmarks/skillbench-venus-s.tar.gz -C benchmarks

size=50k
hf download inclusionAI/skill-venus-data "skill_corpus/corpus-$size/skills.jsonl" \
  --repo-type dataset \
  --local-dir downloads/skill-venus-data
```

Build the index and rank the skills for each query. Use a separate index directory for each model and corpus.

```bash
python evaluation/search/evaluate.py retrieve \
  --model "$model" \
  --corpus "downloads/skill-venus-data/skill_corpus/corpus-$size/skills.jsonl" \
  --index-dir "runs/venus-$size-index" \
  --output runs/venus-rankings.jsonl
```

Score the rankings against the benchmark judgments.

```bash
python evaluation/search/evaluate.py score \
  --rankings runs/venus-rankings.jsonl \
  --output runs/venus-metrics.json
```

After downloading and extracting [SkillBench-Venus-S from Hugging Face](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/benchmarks/README.md#skillbench-venus-s), pass `--queries downloads/skill-venus-data/benchmarks/skillbench-venus-s/queries.jsonl` to both commands and `--qrels downloads/skill-venus-data/benchmarks/skillbench-venus-s/qrels.tsv` to `score`.

Report the corpus size with your scores. The main paper results use `size=full`. [Paper results](../../README.md#skill-search-performance)

### Use the prebuilt 0.6B index

With the released model, you can reuse the corpus embeddings and encode only the queries. Extract the benchmark and set `model` and `size` as shown above.

```bash
hf download inclusionAI/skill-venus-data \
  --repo-type dataset \
  --include "skill_corpus/corpus-$size/indexes/skill-venus-0.6b/*" \
  --local-dir downloads/skill-venus-data
```

Use this ranking command in place of the one above. Then score `runs/venus-rankings.jsonl` as shown above. You can also pass `--corpus` to verify the index against a local copy of `skills.jsonl`.

```bash
python evaluation/search/evaluate.py retrieve \
  --model "$model" \
  --prebuilt-index "downloads/skill-venus-data/skill_corpus/corpus-$size/indexes/skill-venus-0.6b" \
  --output runs/venus-rankings.jsonl
```

## SkillRet

After [Setup](#setup), run the preparation script in a new output directory. It downloads the test split and writes `queries.jsonl`, `skills.jsonl`, and `qrels.tsv`. This evaluation uses SkillRet's own skill collection. [SkillRet dataset](https://huggingface.co/datasets/ThakiCloud/SKILLRET)

```bash
python benchmarks/prepare_external.py skillret \
  --output downloads/skillret-test
```

If you already downloaded the split, add `--source /path/to/skillret-snapshot`. Use the directory containing the upstream `data/queries/test.jsonl`, `data/skills/test.jsonl`, and `data/qrels/test.jsonl`.

Run the model on the converted SkillRet collection and queries.

```bash
python evaluation/search/evaluate.py retrieve \
  --model "$model" \
  --corpus downloads/skillret-test/skills.jsonl \
  --queries downloads/skillret-test/queries.jsonl \
  --index-dir runs/skillret-index \
  --output runs/skillret-rankings.jsonl
```

Score the rankings with SkillRet's relevance judgments. `--skillret` adds Recall@10 and nDCG@10.

```bash
python evaluation/search/evaluate.py score \
  --skillret \
  --queries downloads/skillret-test/queries.jsonl \
  --qrels downloads/skillret-test/qrels.tsv \
  --rankings runs/skillret-rankings.jsonl \
  --output runs/skillret-metrics.json
```

## Score your own rankings

Write one JSONL row per query with `query_id` and a `ranking` array of skill IDs in rank order. Pass the file to `evaluate.py score --rankings` and use `--queries` and `--qrels` to specify the test set if needed.

The scorer reports macro Hit@1, Hit@3, Hit@5, Recall@5, and nDCG@5. Use `--skillret` to also report Recall@10 and nDCG@10.
