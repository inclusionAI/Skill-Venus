"""Download a pinned upstream benchmark and prepare it for Skill-Venus evaluation."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
import tempfile

SKILLRET_FILES = tuple(f"data/{kind}/test.jsonl" for kind in ("queries", "skills", "qrels"))
SKILLEVAL_PATHS = ("tasks", "manifests", "tools")
SOURCES = {
    "skillret": ("ThakiCloud/SKILLRET", "6583d7d2ed07644d0fb8938ed8178f3a7dc42a12", SKILLRET_FILES),
    "skilleval": (
        "Artemis0430/skilleval-v1",
        "0ec89a991273d40ec8c6a621eff7a05022aee66e",
        (*[f"{folder}/*" for folder in SKILLEVAL_PATHS], "README.md", "LICENSE*", "NOTICE*"),
    ),
}


def read_rows(path):
    compressed = path.with_suffix(path.suffix + ".gz")
    opener = open
    if not path.is_file() and compressed.is_file():
        path, opener = compressed, gzip.open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_skillret(source, output):
    queries = [
        {"id": row["id"], "query": row["query"], "benchmark": "skillret"}
        for row in read_rows(source / SKILLRET_FILES[0])
    ]
    skills = [
        {"skill_id": row["id"], "name": row["name"], "description": row["description"], "body": row["skill_md"]}
        for row in read_rows(source / SKILLRET_FILES[1])
    ]
    qrels = read_rows(source / SKILLRET_FILES[2])
    query_ids = {row["id"] for row in queries}
    skill_ids = {row["skill_id"] for row in skills}
    if len(query_ids) != len(queries) or len(queries) != 4392:
        raise ValueError("Expected 4,392 unique SkillRet test queries.")
    if len(skill_ids) != len(skills) or len(skills) != 6006:
        raise ValueError("Expected 6,006 unique SkillRet test skills.")
    pairs = set()
    for row in qrels:
        pair = row["query_id"], row["skill_id"]
        if pair in pairs or pair[0] not in query_ids or pair[1] not in skill_ids or row["relevance"] not in (0, 1):
            raise ValueError(f"Invalid SkillRet judgment: {pair}")
        pairs.add(pair)
    if len({row["query_id"] for row in qrels if row["relevance"] == 1}) != len(query_ids):
        raise ValueError("Every SkillRet test query must have a positive judgment.")
    output.mkdir()
    write_rows(output / "queries.jsonl", queries)
    write_rows(output / "skills.jsonl", skills)
    with (output / "qrels.tsv").open("x", encoding="utf-8") as stream:
        for row in qrels:
            stream.write(f'{row["query_id"]}\t0\t{row["skill_id"]}\t{row["relevance"]}\n')
    return f"{len(queries):,} queries, {len(skills):,} skills, and {len(qrels):,} judgments"


def prepare_skilleval(source, output):
    tasks = sorted(path for path in (source / "tasks").iterdir() if path.is_dir())
    if len(tasks) != 100:
        raise ValueError("Expected 100 SkillEval v1 tasks.")
    for task in tasks:
        for name in ("instruction.md", "task.json", "tests/evaluate_skillssh_objective_outputs.py"):
            if not (task / name).is_file():
                raise ValueError(f"Missing SkillEval v1 file: {task.name}/{name}")
        if not (task / "environment/skills").is_dir():
            raise ValueError(f"Missing SkillEval v1 reference skills: {task.name}")
    output.mkdir()
    for folder in SKILLEVAL_PATHS:
        shutil.copytree(source / folder, output / folder)
    for file in source.iterdir():
        if file.is_file() and (file.name == "README.md" or file.name.startswith(("LICENSE", "NOTICE"))):
            shutil.copy2(file, output / file.name)
    return f"{len(tasks)} tasks with their original inputs, reference skills, and graders"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=tuple(SOURCES))
    parser.add_argument("--source", type=Path, help="Use an existing upstream snapshot instead of downloading.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the prepared benchmark.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    source = args.source.resolve() if args.source else None
    if source and (not source.is_dir() or source in output.parents):
        parser.error("Use an existing source directory and an output outside it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".skill-venus-benchmark-", dir=output.parent) as temporary:
        stage = Path(temporary)
        if source is None:
            from huggingface_hub import snapshot_download

            repo, revision, files = SOURCES[args.benchmark]
            source = Path(snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=list(files)))
        prepared = stage / "prepared"
        prepare = prepare_skillret if args.benchmark == "skillret" else prepare_skilleval
        result = prepare(source, prepared)
        prepared.rename(output)
    print(f"Prepared {result} in {output}")


if __name__ == "__main__":
    main()
