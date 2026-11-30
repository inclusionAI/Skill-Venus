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

Create an environment and install Harbor and the Hugging Face CLI.

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r evaluation/end_to_end/requirements.txt huggingface_hub
```

Build the agent, network, and grader images.

```bash
docker build -f docker/Dockerfile.agent -t skillbench-venus-agent:opencode docker

docker build -t skillbench-venus:egress docker/egress

docker build --platform linux/amd64 \
  -f docker/Dockerfile.grader \
  -t skill-venus-grader:local docker
```

Set the agent model ID and its OpenAI-compatible API base URL. Use a URL reachable from Docker. For an API that requires credentials, use a gateway that adds them outside the agent container.

```bash
model=your-served-model-id
model_url=https://model.example.org/v1
```

## Run SkillBench-Venus-E

Extract the bundled benchmark once. If you downloaded and extracted it from Hugging Face, add `--dataset downloads/skill-venus-data/benchmarks/skillbench-venus-e` to the run commands below. [SkillBench-Venus-E download](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/benchmarks/README.md#skillbench-venus-e)

```bash
tar --no-same-owner -xzf benchmarks/skillbench-venus-e.tar.gz -C benchmarks
```

Run one task with its reference skills.

```bash
python evaluation/end_to_end/run.py \
  --setting gold \
  --task-id 01fce2e98fba4d0c_q1 \
  --model "$model" \
  --model-url "$model_url" \
  --output runs/venus-gold
```

Set `--setting none` to run with task inputs only. Omit `--task-id` to run all 250 tasks.

## Run meta

### Download the corpus files

For local use, start with Python 3.12 and install the Hugging Face CLI with `python -m pip install huggingface_hub`.

Choose `50k`, `100k`, `500k`, or `full`. Download the BM25 index and complete skill packages for that size. The search server uses the BM25 database for skill metadata, including when you select Qwen3 or Skill-Venus Embedding 0.6B for ranking. [Skill-Venus Corpus](https://huggingface.co/datasets/inclusionAI/skill-venus-data/blob/main/skill_corpus/README.md)

```bash
size=50k
data_root=downloads/skill-venus-data
corpus_root="$data_root/skill_corpus"
db="$corpus_root/corpus-$size/indexes/bm25/index.sqlite3"
packages="$corpus_root/skill-files-$size"

hf download inclusionAI/skill-venus-data \
  --repo-type dataset \
  --include "skill_corpus/corpus-$size/indexes/bm25/*" \
  --include "skill_corpus/skill-files-$size/*" \
  --local-dir "$data_root"
```

### Run meta with BM25

Start the search and fetch server in the same shell. For an embedding model or your own retriever, use one of the alternatives below.

```bash
python evaluation/end_to_end/serve_corpus.py serve \
  --index "$db" \
  --skill-archives "$packages" \
  --host 0.0.0.0 \
  --port 8768
```

### Use Qwen3-Embedding-0.6B

Install the encoder dependencies in the same environment.

```bash
python -m pip install -r evaluation/end_to_end/requirements-qwen3.txt
```

Download the index for your corpus size and the embedding model.

```bash
hf download inclusionAI/skill-venus-data \
  --repo-type dataset \
  --include "skill_corpus/corpus-$size/indexes/qwen3/*" \
  --local-dir "$data_root"

hf download Qwen/Qwen3-Embedding-0.6B \
  --local-dir downloads/qwen3-embedding
```

Start the server. Use `--device cpu` if you want to encode queries on CPU.

```bash
python evaluation/end_to_end/serve_corpus.py serve \
  --index "$db" \
  --skill-archives "$packages" \
  --qwen3-index "$corpus_root/corpus-$size/indexes/qwen3" \
  --qwen3-model downloads/qwen3-embedding \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 8769
```

### Use Skill-Venus Embedding 0.6B

From the repository root, use the corpus files downloaded above. Install the inference dependencies and download the model and its prebuilt index for the same corpus size. You can run this service without Harbor.

```bash
python -m pip install -r evaluation/search/requirements.txt huggingface_hub zstandard

hf download inclusionAI/skill-venus-data \
  --repo-type dataset \
  --include "skill_corpus/corpus-$size/indexes/skill-venus-0.6b/*" \
  --local-dir "$data_root"

hf download inclusionAI/skill-venus-embedding-0.6b \
  --local-dir downloads/skill-venus-0.6b
```

Start the service. The example uses CPU. For a CUDA GPU, use `--device cuda:0`.

```bash
python evaluation/end_to_end/serve_corpus.py serve \
  --index "$db" \
  --skill-archives "$packages" \
  --skill-venus-model downloads/skill-venus-0.6b \
  --skill-venus-index "$corpus_root/corpus-$size/indexes/skill-venus-0.6b" \
  --device cpu \
  --host 127.0.0.1 \
  --port 8770
```

### Connect a local agent

Follow the [corpus download steps](#download-the-corpus-files) and [start the Skill-Venus server](#use-skill-venus-embedding-06b). In another shell, [install the Meta Skill and its CLI](../../skills/skill-search/README.md#install). Point the CLI to the local service.

```bash
export SKILL_SEARCH_BACKEND=skill-venus
export SKILL_SEARCH_URL=http://127.0.0.1:8770
skill-search search "inspect Redis instance backups" --top-k 5
```

Pass one ID from the results, including its `skill-venus:` prefix, to `skill-search fetch`. Launch your agent with the same environment variables so the Meta Skill can search and fetch through the local service.

### Use your own retriever

Pass `--ranker module:function` to `serve_corpus.py`. Your `rank(query, top_k)` function must support concurrent calls and return unique corpus skill IDs in rank order. If you run your own HTTP server, implement the search and fetch API and pass its URL to `--search-url`. [API contract](search-api.md)

### Run the agent

Leave the search server running. In a second shell, activate the same environment and set `model` and `model_url` again. Set `search_url` to an address reachable from Docker. The examples above use port 8768 for BM25, 8769 for Qwen3, and 8770 for Skill-Venus Embedding 0.6B. To use Skill-Venus Embedding 0.6B from Harbor, restart the server with `--host 0.0.0.0` and set `search_url` to the Docker-reachable host address on port 8770.

```bash
source .venv/bin/activate
search_url=http://your-docker-reachable-host:8768

python evaluation/end_to_end/run.py \
  --setting meta \
  --task-id 01fce2e98fba4d0c_q1 \
  --model "$model" \
  --model-url "$model_url" \
  --search-url "$search_url" \
  --output runs/venus-meta-50k
```

## Run SkillEval v1

Complete [Setup](#setup) first. The preparation script downloads the benchmark from Hugging Face and puts its 100 tasks, inputs, reference skills, and graders in the layout the evaluator expects. Run it once with a new output directory. [SkillEval v1 dataset](https://huggingface.co/datasets/Artemis0430/skilleval-v1)

```bash
python benchmarks/prepare_external.py skilleval \
  --output downloads/skilleval-v1
```

For a local download, add `--source /path/to/skilleval-v1-snapshot`. Use the directory containing the upstream `tasks/`, `manifests/`, and `tools/`.

Try one task with its reference skills.

```bash
task_id=sb-skillssh-evalhard100-20260707-r00-k1-0001-github-actions-docs

python evaluation/end_to_end/run.py \
  --benchmark skilleval \
  --dataset downloads/skilleval-v1 \
  --setting gold \
  --task-id "$task_id" \
  --model "$model" \
  --model-url "$model_url" \
  --output runs/skilleval-gold
```

Omit `--task-id` to run all 100 tasks. Set `--setting none` for a run with task inputs only. For `--setting meta`, also extract the SkillBench-Venus-E archive to load its search tool, start a [search server](#run-meta), and pass `--search-url "$search_url"`.

## Read results

Each attempt gives the agent 1,800 seconds. The output directory contains the Harbor configuration, `jobs/` with per-task results and grader logs, and `summary.json`. The launcher exits with an error if any expected trial is missing or unscored. Only a complete set of scores gets a `mean_reward`. For an incomplete run, the summary reports counts and labels any mean over scored trials as `partial_mean_reward`.

If an unscored trial has a saved submission under `venus-grader/submission/`, run `regrade.py` with the trial directory and a new output path. This scores the saved submission without rerunning the agent.

```bash
trial=runs/venus-gold/jobs/JOB/TRIAL
recovery=runs/venus-gold-recovery
python evaluation/end_to_end/regrade.py --trial "$trial" --output "$recovery"

PYTHONPATH=evaluation/end_to_end python -m venus_harbor.results \
  --run runs/venus-gold \
  --recovery "$recovery/grading.json" \
  --output runs/venus-gold-recovered-summary.json
```

Pass `--recovery` once per recovered trial when rebuilding the summary. Capture failures and missing trial records still appear as incomplete.

<details>
<summary>Docker recovery details</summary>

The host verifier reports scores to Harbor. It captures OpenCode's event stream, builds the ATIF trajectory in the host log directory, and seals the submission and any captured trajectory in `venus-grader/submission/` before grading. Manual regrading uses the original grader image and checks the hashes of the submission and task files.

For SkillBench-Venus-E, the launcher can retry transient grading failures up to twice within the original verifier time limit. Each retry uses the hash-checked submission, task files and grader image. The launcher retries only after confirming that container creation never started or that the container was removed and did not run out of memory. Retry logs are under `venus-grader/grading/attempt-02/` and `attempt-03/`. The launcher leaves time to remove the grading container before the deadline. The offline engine uses the Unix socket of the Docker CLI context.

If pausing fails transiently during capture, the launcher checks the container state. It continues if the container is paused and retries the pause once if it is still running. It also retries a transient copy failure once while the container is frozen. If capture fails, any files it copied stay in `venus-grader/capture-failed/` for inspection.

</details>

For the main paper results, use `size=full` for `meta` and set `--attempts 3` for each setting. [Paper results](../../README.md#end-to-end-task-performance)

Use a new `--output` directory for each run. Set `--concurrency` for parallel tasks and `--attempts` for repeated trials. Use `--prepare-only` to inspect task setup or `--nop` to check the grading environment without a model.
