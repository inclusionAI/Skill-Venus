# End-to-end evaluation

Run SkillBench-Venus-E or SkillEval v1 with Harbor. Harbor runs each task in its own agent container and scores the submission with a grader.

| Setting | What the agent receives |
| --- | --- |
| `none` | Task instructions and inputs |
| `gold` | Task instructions, inputs, and preinstalled reference skills |
| `meta` | Task instructions, inputs, and a tool to search for and fetch skills |

For SkillBench-Venus-E, `gold` and `meta` use the same hint.

## Setup

Run from the repository root on Linux x86-64 with Python 3.12, Docker, Docker Compose, and nftables support.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/end_to_end/requirements.txt huggingface_hub
docker build -f docker/Dockerfile.agent -t skillbench-venus-agent:opencode docker
docker build -t skillbench-venus:egress docker/egress
docker build --platform linux/amd64 -f docker/Dockerfile.grader -t skill-venus-grader:local docker
```

## Run SkillBench-Venus-E

Extract the benchmark and set the agent model ID and OpenAI-compatible API base URL. The URL must be reachable from Docker. If the API needs credentials, use a gateway that adds them outside the agent container.

```bash
tar --no-same-owner -xzf benchmarks/skillbench-venus-e.tar.gz -C benchmarks

model=your-served-model-id
model_url=https://model.example.org/v1
task_id=01fce2e98fba4d0c_q1
python evaluation/end_to_end/run.py --setting gold --task-id "$task_id" \
  --model "$model" --model-url "$model_url" --output runs/venus-gold
```

Set `--setting none` to run with task inputs only. Omit `--task-id` to run all 250 tasks. Pass `--dataset` to use a local benchmark download instead of the extracted archive.

## Run meta with BM25

Download the BM25 index and skill packages for the same corpus size. The server uses the index to rank skills and returns the complete package when the agent fetches a skill. [Skill-Venus Corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-corpus)

```bash
size=50k
corpus_root=downloads/corpus
hf download inclusionAI/skill-venus-corpus --repo-type dataset \
  --include "corpus-$size/indexes/bm25/*" --include "skill-files-$size/*" \
  --local-dir "$corpus_root"
packages="$corpus_root/skill-files-$size"
db="$corpus_root/corpus-$size/indexes/bm25/index.sqlite3"
python evaluation/end_to_end/serve_corpus.py serve --index "$db" \
  --skill-archives "$packages" --host 0.0.0.0 --port 8768
```

With the server running, open a second shell, activate the same Python environment, and set `model`, `model_url`, and `task_id` as above. Use a search URL reachable from the agent container.

```bash
search_url=http://your-docker-reachable-host:8768
python evaluation/end_to_end/run.py --setting meta --task-id "$task_id" \
  --model "$model" --model-url "$model_url" --search-url "$search_url" \
  --output runs/venus-meta-50k
```

### Use Qwen3-Embedding-0.6B

Use the same `size`, `corpus_root`, `db`, and `packages` values. Download the matching vector index and encoder.

```bash
python -m pip install -r evaluation/end_to_end/requirements-qwen3.txt
hf download inclusionAI/skill-venus-corpus --repo-type dataset \
  --include "corpus-$size/indexes/qwen3/*" --local-dir "$corpus_root"
hf download Qwen/Qwen3-Embedding-0.6B --local-dir downloads/qwen3-embedding
python evaluation/end_to_end/serve_corpus.py serve --index "$db" \
  --skill-archives "$packages" --host 0.0.0.0 --port 8769 \
  --qwen3-index "$corpus_root/corpus-$size/indexes/qwen3" \
  --qwen3-model downloads/qwen3-embedding --device cuda:0
```

Point `--search-url` at the new server on port 8769. `--model` still specifies the agent model. Use `--device cpu` for a CPU embedding server.

### Use your own retriever

Pass `--ranker module:function` to `serve_corpus.py`. Your `rank(query, top_k)` function must support concurrent calls and return unique corpus skill IDs in rank order. If you run your own HTTP server, implement the search and fetch API and pass its URL to `--search-url`. [API contract](search-api.md)

## Run SkillEval v1

Download the pinned SkillEval v1 dataset from Hugging Face. Add `--source` to use an existing upstream snapshot. Set `model` and `model_url` as in the SkillBench-Venus-E example.

```bash
python -m pip install huggingface_hub
python benchmarks/prepare_external.py skilleval --output downloads/skilleval-v1
python evaluation/end_to_end/run.py --benchmark skilleval --dataset downloads/skilleval-v1 --setting gold \
  --task-id sb-skillssh-evalhard100-20260707-r00-k1-0001-github-actions-docs \
  --model "$model" --model-url "$model_url" --output runs/skilleval-gold
```

Omit `--task-id` to run all 100 tasks. For `meta`, also extract SkillBench-Venus-E to load its search tool and pass `--search-url`.

## Read results

Each attempt gives the agent 1,800 seconds. The output directory contains the Harbor configuration and `jobs/` with per-task result files, trajectories, and grader logs. Report mean task score, timeouts, and unscored attempts for the same tasks. State how unscored attempts enter the mean.

For the main paper results, use `size=full` for `meta` and set `--attempts 3` for each setting. [Paper results](../../README.md#end-to-end-task-performance)

Use a new `--output` directory for each run. Set `--concurrency` for parallel tasks and `--attempts` for repeated trials. Use `--prepare-only` to inspect task setup or `--nop` to check the grading environment without a model.
