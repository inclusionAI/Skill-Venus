"""Run dense skill search or score saved rankings for SkillBench-Venus-S."""
import argparse
import json
from pathlib import Path

from skill_venus_retrieval.metrics import evaluate, load_qrels, load_queries

BUNDLED_DATASET = Path(__file__).resolve().parents[2] / "benchmarks" / "skillbench-venus-s"


def output_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8")


def retrieve(args):
    import numpy as np
    from skill_venus_retrieval.encoder import Encoder
    from skill_venus_retrieval.index import batches, model_fingerprint, open_index, sha, top_k, write_index

    config = args.model / "retrieval_config.json"
    settings = json.loads(config.read_text())
    dimension = settings["embedding_dimension"]
    fingerprint = {"model_fingerprint": model_fingerprint(args.model)}
    if args.corpus:
        fingerprint["corpus_sha256"] = sha(args.corpus)
    if args.index_dir:
        fingerprint.update(
            encode_precision="bf16-autocast" if args.device.startswith("cuda") else "float32",
            document_batch_size=args.document_batch_size,
        )
    encode = Encoder(args.model, settings, args.device)
    if args.index_dir and not args.index_dir.exists():
        write_index(args.index_dir, args.corpus, encode, dimension, args.document_batch_size, fingerprint)
    documents, skill_ids = open_index(args.prebuilt_index or args.index_dir, fingerprint, dimension)
    queries = list(load_queries(args.queries).values())
    query_vectors = np.concatenate([
        encode([settings["query_prefix"] + row["query"].strip() for row in batch])
        for batch in batches(queries, args.query_batch_size)
    ])
    if query_vectors.shape != (len(queries), dimension) or not np.isfinite(query_vectors).all():
        raise ValueError("Invalid query embeddings")

    with output_file(args.output) as stream:
        for start in range(0, len(queries), args.score_batch_size):
            indices, scores = top_k(
                query_vectors[start:start + args.score_batch_size],
                documents, args.top_k, args.document_block_size,
            )
            for offset, (ids, values) in enumerate(zip(indices, scores)):
                hits = [
                    {"rank": rank, "skill_id": skill_ids[idx], "score": float(value)}
                    for rank, (idx, value) in enumerate(zip(ids, values), 1)
                ]
                row = {"query_id": queries[start + offset]["id"], "results": hits}
                stream.write(json.dumps(row) + "\n")


def score(args):
    queries = load_queries(args.queries)
    gold = load_qrels(args.qrels, queries)
    report = evaluate(queries, gold, args.rankings, (5, 10) if args.skillret else (5,))
    with output_file(args.output) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["metrics"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ranking = sub.add_parser("retrieve", help="Produce ranked skill IDs from skill text or a prebuilt index")
    for name in ("model", "output"):
        ranking.add_argument(f"--{name}", type=Path, required=True)
    ranking.add_argument("--corpus", type=Path, help="Corpus JSONL for encoding or index verification")
    index = ranking.add_mutually_exclusive_group(required=True)
    index.add_argument("--index-dir", type=Path, help="Build or reuse a local index")
    index.add_argument("--prebuilt-index", type=Path, help="Use a downloaded index without encoding documents")
    ranking.add_argument("--queries", type=Path, default=BUNDLED_DATASET / "queries.jsonl",
                         help="Query file (defaults to the bundled SkillBench-Venus-S)")
    ranking.add_argument("--device", default="cuda:0")
    ranking.add_argument("--document-batch-size", type=int, default=8)
    ranking.add_argument("--query-batch-size", type=int, default=1)
    ranking.add_argument("--score-batch-size", type=int, default=16)
    ranking.add_argument("--document-block-size", type=int, default=16384)
    ranking.add_argument("--top-k", type=int, default=20)

    scoring = sub.add_parser("score", help="Score rankings against TREC qrels")
    scoring.add_argument("--queries", type=Path, default=BUNDLED_DATASET / "queries.jsonl",
                         help="Query file (defaults to the bundled SkillBench-Venus-S)")
    scoring.add_argument("--qrels", type=Path, default=BUNDLED_DATASET / "qrels.tsv",
                         help="Judgments file (defaults to the bundled SkillBench-Venus-S)")
    scoring.add_argument("--skillret", action="store_true", help="Also report Recall@10 and nDCG@10")
    for name in ("rankings", "output"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if not args.queries.is_file():
        parser.error(f"Query file missing: {args.queries}. Extract benchmarks/skillbench-venus-s.tar.gz or pass --queries.")
    if args.command == "score" and not args.qrels.is_file():
        parser.error(f"Judgments file missing: {args.qrels}. Extract benchmarks/skillbench-venus-s.tar.gz or pass --qrels.")
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.command == "retrieve":
        if args.index_dir and not args.corpus:
            parser.error("--corpus is required with --index-dir")
        limits = (args.document_batch_size, args.query_batch_size, args.score_batch_size, args.document_block_size)
        if min(limits) <= 0 or args.top_k < 5:
            parser.error("Batch and block sizes must be positive, and --top-k must be at least 5")
        retrieve(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
