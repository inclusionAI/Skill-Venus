"""Score complete SkillBench-Venus-S rankings with binary TREC qrels."""
import gzip
import json
import math
from collections import defaultdict


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_queries(path):
    queries = {}
    for row in jsonl(path):
        query_id = row["id"]
        if query_id in queries or not row["query"].strip():
            raise ValueError(f"Duplicate or empty query: {query_id}")
        queries[query_id] = row
    if not queries:
        raise ValueError("No queries found")
    return queries


def load_qrels(path, queries):
    gold = {query_id: set() for query_id in queries}
    judged = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        query_id, iteration, skill_id, label = line.split()
        key = query_id, skill_id
        if query_id not in gold or iteration != "0" or label not in {"0", "1"} or key in judged:
            raise ValueError(f"Invalid qrels row: {line}")
        judged.add(key)
        if label == "1":
            gold[query_id].add(skill_id)
    if not all(gold.values()):
        raise ValueError("Every evaluation query must have a positive judgment")
    return gold


def score(ranked, gold, cutoffs=(5,)):
    """Binary metrics using the frozen evaluation's discount and denominator."""
    top = ranked[:5]
    rel = [int(skill_id in gold) for skill_id in top]
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(rel))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(5, len(gold))))
    metrics = {
        "hit@1": float(any(rel[:1])),
        "hit@3": float(any(rel[:3])),
        "hit@5": float(any(rel)),
        "recall@5": sum(rel) / len(gold),
        "ndcg@5": dcg / ideal,
    }
    for k in cutoffs:
        if k == 5:
            continue
        hits = [int(skill_id in gold) for skill_id in ranked[:k]]
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(gold))))
        metrics.update({f"recall@{k}": sum(hits) / len(gold), f"ndcg@{k}": dcg / ideal})
    return metrics


def average(rows):
    return {key: math.fsum(row[key] for row in rows) / len(rows) for key in rows[0]}


def evaluate(queries, gold, rankings_path, cutoffs=(5,)):
    per_query = {}
    for row in jsonl(rankings_path):
        query_id = row["query_id"]
        if query_id in per_query or query_id not in queries:
            raise ValueError(f"Duplicate or unknown ranked query: {query_id}")
        if "results" in row:
            ranked = [hit["skill_id"] for hit in row["results"]]
        else:
            ranked = row["ranking"]
        if not isinstance(ranked, list) or not all(isinstance(sid, str) for sid in ranked):
            raise ValueError(f"Invalid ranking for {query_id}")
        if len(ranked) != len(set(ranked)):
            raise ValueError(f"Duplicate skill in ranking for {query_id}")
        per_query[query_id] = score(ranked, gold[query_id], cutoffs)
    missing = set(queries) - per_query.keys()
    if missing:
        raise ValueError(f"Missing rankings for {len(missing)} queries")
    sources = defaultdict(list)
    for query_id, row in queries.items():
        sources[row.get("benchmark", "unknown")].append(per_query[query_id])
    return {
        "queries": len(queries),
        "positive_pairs": sum(map(len, gold.values())),
        "metrics": average(list(per_query.values())),
        "by_source": {name: {"queries": len(rows), "metrics": average(rows)} for name, rows in sorted(sources.items())},
        "per_query": per_query,
    }
