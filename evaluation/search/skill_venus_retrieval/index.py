"""Build and reuse exact-search indexes with a stable corpus order."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .encoder import skill_text
from .metrics import jsonl


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_fingerprint(directory):
    # Include the files that define the tokenizer, model, and input contract.
    settings = ["config.json", "tokenizer.json", "tokenizer_config.json", "retrieval_config.json"]
    optional = ["special_tokens_map.json", "added_tokens.json", "model.safetensors.index.json"]
    weights = sorted(path.name for path in directory.glob("*.safetensors"))
    if not weights:
        raise ValueError("No safetensors weights in the model directory")
    files = settings + [name for name in optional if (directory / name).exists()] + weights
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode("utf-8"))
        digest.update(bytes.fromhex(sha(directory / name)))
    return digest.hexdigest()


def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def write_index(path, corpus, encode, dimension, batch_size, fingerprint):
    import numpy as np

    with corpus.open("rb") as stream:
        count = sum(1 for line in stream if line.strip())
    if count == 0:
        raise ValueError("Corpus is empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        vectors = np.lib.format.open_memmap(
            temporary / "embeddings.f32.npy", mode="w+", dtype="float32", shape=(count, dimension),
        )
        offset = 0
        seen = set()
        with (temporary / "docids.jsonl").open("w", encoding="utf-8") as stream:
            for batch in batches(jsonl(corpus), batch_size):
                embeddings = encode([skill_text(row) for row in batch])
                if embeddings.shape != (len(batch), dimension) or not np.isfinite(embeddings).all():
                    raise ValueError(f"Invalid embeddings at corpus row {offset}")
                vectors[offset:offset + len(batch)] = embeddings
                for row in batch:
                    skill_id = row["skill_id"]
                    if skill_id in seen:
                        raise ValueError(f"Duplicate skill ID: {skill_id}")
                    seen.add(skill_id)
                    stream.write(json.dumps({"skill_id": skill_id}, ensure_ascii=False) + "\n")
                offset += len(batch)
                if offset % (batch_size * 1000) == 0:
                    print(f"Encoded {offset:,} / {count:,} documents", flush=True)
        vectors.flush()
        del vectors
        if offset != count or sha(corpus) != fingerprint["corpus_sha256"]:
            raise ValueError("Corpus changed during encoding")
        files = {name: sha(temporary / name) for name in ("docids.jsonl", "embeddings.f32.npy")}
        manifest = {**fingerprint, "documents": count, "dimension": dimension, "files": files}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def open_index(path, fingerprint, dimension):
    import numpy as np

    manifest = json.loads((path / "manifest.json").read_text())
    if any(manifest.get(key) != value for key, value in fingerprint.items()):
        raise ValueError("Choose an index directory that matches this corpus, model, and precision")
    for name in ("docids.jsonl", "embeddings.f32.npy"):
        if sha(path / name) != manifest["files"][name]:
            raise ValueError(f"Cached index checksum mismatch: {name}")
    vectors = np.load(path / "embeddings.f32.npy", mmap_mode="r")
    skill_ids = [row["skill_id"] for row in jsonl(path / "docids.jsonl")]
    if (
        vectors.shape != (manifest["documents"], dimension)
        or vectors.dtype != np.float32
        or len(skill_ids) != len(vectors)
        or len(set(skill_ids)) != len(skill_ids)
    ):
        raise ValueError("Invalid index shape or document IDs")
    return vectors, skill_ids


def top_k(queries, documents, k, block_size):
    """Score all rows and break exact ties by original corpus order."""
    import numpy as np

    count = len(queries)
    best_ids = np.empty((count, 0), dtype=np.int64)
    best_scores = np.empty((count, 0), dtype=np.float32)
    for start in range(0, len(documents), block_size):
        scores = queries @ documents[start:start + block_size].T
        ids = np.broadcast_to(np.arange(start, start + scores.shape[1]), scores.shape)
        scores = np.concatenate((best_scores, scores), axis=1)
        ids = np.concatenate((best_ids, ids), axis=1)
        order = np.lexsort((ids, -scores), axis=1)[:, :k]
        best_ids = np.take_along_axis(ids, order, axis=1)
        best_scores = np.take_along_axis(scores, order, axis=1)
    return best_ids, best_scores
