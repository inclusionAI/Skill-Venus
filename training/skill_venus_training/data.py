"""Load the released training rows and resolve their skill IDs."""
import gzip
import hashlib
import json
import random
import sqlite3


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def skill_text(row):
    body = row["body"].lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = body.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        for offset, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                body = "".join(lines[offset + 1:]).lstrip("\n")
                break
    return " | ".join((row["name"], row["description"], body))


def load_utility(directory):
    queries = {}
    for row in jsonl(directory / "queries.jsonl"):
        query_id = row["query_id"]
        if query_id in queries:
            raise ValueError(f"Duplicate Utility query ID: {query_id}")
        queries[query_id] = row
    targets = list(jsonl(directory / "positives.jsonl"))
    return queries, targets


def load_skillret(queries, skills):
    if queries is None:
        return [], {}
    rows = [
        {"query": row["query"], "docids": [skill_id], "positive_ids": positives}
        for row in jsonl(queries)
        for positives in [sorted(set(row["skill_ids"]))]
        for skill_id in positives
    ]
    passages = {
        row["id"]: " | ".join((row.get(key) or "").strip() for key in ("name", "description", "skill_md"))
        for row in jsonl(skills)
    }
    missing = {row["docids"][0] for row in rows} - passages.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} SkillRet passages")
    return rows, passages


def prepare_passages(path, source, queries, targets):
    """Build the training passage cache from preformatted passages or raw corpus rows."""
    needed = {row["positive_skill_id"] for row in targets}
    for row in queries.values():
        needed.update(row["negative_skill_ids"])
    tmp = path.with_suffix(".tmp")
    with sqlite3.connect(tmp) as db:
        db.execute("CREATE TABLE passages (id TEXT PRIMARY KEY, text TEXT NOT NULL) WITHOUT ROWID")
        db.executemany(
            "INSERT INTO passages VALUES (?, ?)",
            (
                (row["skill_id"], row["text"] if "text" in row else skill_text(row))
                for row in jsonl(source)
                if row["skill_id"] in needed
            ),
        )
        count = db.execute("SELECT count(*) FROM passages").fetchone()[0]
    if count != len(needed):
        raise ValueError(f"{len(needed) - count} training passages are missing from the input")
    tmp.rename(path)


def schedule(utility_count, skillret_count, world_size, batch_size, seed=42):
    """Pair source batches using the original shuffled, source-homogeneous schedule."""
    def shuffled(size, shuffle_seed):
        indices = list(range(size))
        random.Random(shuffle_seed).shuffle(indices)
        return indices[:size // world_size * world_size]

    utility = shuffled(utility_count, seed)
    if not utility:
        raise ValueError("Utility needs at least one target row per rank")
    skillret = shuffled(skillret_count, seed)
    if skillret_count and not skillret:
        raise ValueError("SkillRet needs at least one target row per rank")
    result = []
    pair_random = random.Random(seed + 1)
    cycle, offset = 0, 0
    for start in range(0, len(utility), batch_size):
        utility_batch = utility[start:start + batch_size]
        pair = [("utility", utility_batch)]
        if skillret:
            other = []
            while len(other) < len(utility_batch):
                count = min(len(utility_batch) - len(other), len(skillret) - offset)
                other.extend(skillret[offset:offset + count])
                offset += count
                if offset == len(skillret):
                    cycle += 1
                    skillret = shuffled(skillret_count, seed + cycle)
                    offset = 0
            pair.append(("skillret", other))
            pair_random.shuffle(pair)
        result.extend(pair)
    return result


class TrainingData:
    def __init__(self, queries, targets, passages, skillret_rows, skillret_passages, seed):
        self.queries = queries
        self.targets = targets
        self.passages = sqlite3.connect(passages.resolve().as_uri() + "?mode=ro", uri=True)
        self.skillret_rows = skillret_rows
        self.skillret_passages = skillret_passages
        self.seed = seed

    def close(self):
        self.passages.close()

    def row(self, source, index):
        if source == "skillret":
            row = self.skillret_rows[index]
            return {**row, "texts": [self.skillret_passages[row["docids"][0]]]}

        target = self.targets[index]
        query = self.queries[target["query_id"]]
        # The original deterministic draw is keyed by the target row ID.
        seed_fields = ("negative-v1", self.seed, target["row_id"], 0, 0)
        digest = hashlib.sha256(json.dumps(seed_fields, ensure_ascii=False).encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        negatives = query["negative_skill_ids"]
        positive_ids = set(target["loss_mask_ids"])
        if positive_ids.intersection(negatives) or target["positive_skill_id"] not in positive_ids:
            raise ValueError(f"Invalid positive mask for {target['row_id']}")
        docids = [target["positive_skill_id"], *rng.sample(negatives, 7)]
        texts = [self.passages.execute("SELECT text FROM passages WHERE id=?", (sid,)).fetchone()[0] for sid in docids]
        return {"query": query["query"], "docids": docids, "texts": texts, "positive_ids": positive_ids}
