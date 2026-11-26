"""Serve precomputed document embeddings with exact inner-product search."""
import hashlib
import json
from pathlib import Path
import sys
from threading import Lock


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Qwen3Ranker:
    def __init__(self, model, index, device):
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        settings = json.loads((index / "manifest.json").read_text())
        if sha256(model / "model.safetensors") != settings["model_weights_sha256"]:
            raise ValueError("Qwen3 weights do not match the downloaded index")
        for name in ("skill_ids.jsonl", "vectors.npy"):
            if sha256(index / name) != settings["files"][name]:
                raise ValueError(f"Qwen3 index checksum mismatch: {name}")
        with (index / "skill_ids.jsonl").open(encoding="utf-8") as stream:
            self.ids = [json.loads(line) for line in stream]
        vectors = np.load(index / "vectors.npy", mmap_mode="r")
        if (
            vectors.dtype != np.float16
            or vectors.shape != (settings["documents"], settings["dimension"])
            or len(self.ids) != len(vectors) or len(set(self.ids)) != len(vectors)
        ):
            raise ValueError("Invalid Qwen3 index shape or skill IDs")
        self.vectors = torch.from_numpy(vectors.astype(np.float32)).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model, dtype=dtype, local_files_only=True).to(self.device).eval()
        self.prefix = settings["query_prefix"]
        self.length = settings["tokenization"]["content_max_length"]
        self.end_token = self.tokenizer.convert_tokens_to_ids(settings["tokenization"]["append_token"])
        self.corpus_sha256 = settings["corpus_sha256"]
        self.lock = Lock()

    def __call__(self, query, top_k):
        torch = self.torch
        ids = self.tokenizer.encode(
            self.prefix + query.strip(), truncation=True, max_length=self.length, add_special_tokens=False
        )
        input_ids = torch.tensor([ids + [self.end_token]], device=self.device)
        with self.lock, torch.inference_mode():
            hidden = self.model(input_ids=input_ids, use_cache=False).last_hidden_state[0, -1]
            vector = torch.nn.functional.normalize(hidden.float(), dim=0)
            scores = self.vectors @ vector
            top = scores.topk(min(top_k, len(self.ids))).indices.tolist()
        return [self.ids[i] for i in top]


class SkillVenusRanker:
    def __init__(self, model, index, device):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "search"))
        from skill_venus_retrieval.encoder import Encoder
        from skill_venus_retrieval.index import model_fingerprint, open_index, top_k

        manifest = json.loads((index / "manifest.json").read_text())
        settings = json.loads((model / "retrieval_config.json").read_text())
        self.corpus_sha256 = manifest["corpus_sha256"]
        self.vectors, self.ids = open_index(
            index, {"model_fingerprint": model_fingerprint(model)}, settings["embedding_dimension"],
        )
        self.encode = Encoder(model, settings, device)
        self.prefix = settings["query_prefix"]
        self.top_k = top_k
        self.lock = Lock()

    def __call__(self, query, top_k):
        with self.lock:
            vector = self.encode([self.prefix + query.strip()])
            indices, _ = self.top_k(vector, self.vectors, top_k, block_size=65536)
        return [self.ids[i] for i in indices[0]]
