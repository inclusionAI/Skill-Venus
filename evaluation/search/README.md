# Retrieval evaluation

Compare retrievers on SkillBench-Venus-S or SkillRet. For each query, the evaluator ranks skills and scores the ranking against the relevance judgments.

## Setup

Run from the repository root. The examples use a GPU. Add `--device cpu` to the `retrieve` command to run on CPU.

```bash
python -m pip install -r evaluation/search/requirements.txt huggingface_hub
model=downloads/skill-venus-0.6b
hf download inclusionAI/skill-venus-embedding-0.6b --local-dir "$model"
```

You can point `--model` to a downloaded 4B or 8B model, or to a [checkpoint you trained](../../training/README.md).

## SkillBench-Venus-S

Extract the query and judgment files. Choose a size from the [Skill-Venus Corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-corpus).

```bash
tar -xzf benchmarks/skillbench-venus-s.tar.gz -C benchmarks
size=50k
hf download inclusionAI/skill-venus-corpus "corpus-$size/skills.jsonl" \
  --repo-type dataset --local-dir downloads/corpus
python evaluation/search/evaluate.py retrieve \
  --model "$model" --corpus "downloads/corpus/corpus-$size/skills.jsonl" \
  --index-dir "runs/venus-$size-index" --output runs/venus-rankings.jsonl
python evaluation/search/evaluate.py score \
  --rankings runs/venus-rankings.jsonl --output runs/venus-metrics.json
```

Set `size` to `100k`, `500k`, or `full` to use another collection. Use a separate index directory for each model and corpus. Report the corpus size with your scores. The main paper results use `size=full`. [Paper results](../../README.md#skill-search-performance)

### Use the prebuilt 0.6B index

To evaluate the released Skill-Venus Embedding 0.6B model, download the index for your chosen corpus size and encode the queries only. Extract the benchmark and set `model` and `size` as shown above.

```bash
hf download inclusionAI/skill-venus-corpus --repo-type dataset --local-dir downloads/corpus \
  --include "corpus-$size/indexes/skill-venus-0.6b/*"
python evaluation/search/evaluate.py retrieve --model "$model" \
  --prebuilt-index "downloads/corpus/corpus-$size/indexes/skill-venus-0.6b" \
  --output runs/venus-rankings.jsonl
```

Score these rankings with the same `score` command. You can also pass `--corpus` to verify the index against a local copy of `skills.jsonl`.

## SkillRet

Download the pinned SkillRet test split from Hugging Face and convert it to a corpus, queries, and relevance judgments. Pass `--source` to use an existing upstream snapshot.

```bash
python benchmarks/prepare_external.py skillret --output downloads/skillret-test
python evaluation/search/evaluate.py retrieve \
  --model "$model" --corpus downloads/skillret-test/skills.jsonl \
  --queries downloads/skillret-test/queries.jsonl --index-dir runs/skillret-index \
  --output runs/skillret-rankings.jsonl
python evaluation/search/evaluate.py score --skillret \
  --queries downloads/skillret-test/queries.jsonl --qrels downloads/skillret-test/qrels.tsv \
  --rankings runs/skillret-rankings.jsonl --output runs/skillret-metrics.json
```

## Score your own rankings

Write one JSONL row per query with `query_id` and a `ranking` array of skill IDs in rank order. Pass the file to `evaluate.py score --rankings` and use `--queries` and `--qrels` to specify the test set if needed.

The scorer reports macro Hit@1, Hit@3, Hit@5, Recall@5, and nDCG@5. Use `--skillret` to also report Recall@10 and nDCG@10.
