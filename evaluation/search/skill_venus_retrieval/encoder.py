"""Skill text formatting and query/document embeddings."""

def skill_text(row):
    body = row["body"].lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = body.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        for offset, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                body = "".join(lines[offset + 1:]).lstrip("\n")
                break
    return " | ".join((row["name"], row["description"], body))


class Encoder:
    def __init__(self, directory, settings, device):
        import torch
        import torch.nn.functional as functional
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.functional = torch, functional
        self.device = torch.device(device)
        self.settings = settings["tokenization"]
        self.tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left", local_files_only=True)
        self.model = AutoModel.from_pretrained(
            directory, dtype=torch.float32, local_files_only=True,
        ).eval().to(self.device)
        self.model.config.use_cache = False
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

    def __call__(self, texts):
        torch = self.torch
        config = self.settings
        extra = {"add_special_tokens": config["add_special_tokens"]} if "add_special_tokens" in config else {}
        batch = self.tokenizer(
            texts, padding=False, truncation=True, max_length=config["content_max_length"], **extra,
        )
        if config.get("append_token"):
            end = self.tokenizer.convert_tokens_to_ids(config["append_token"])
            if end is None or self.tokenizer.convert_ids_to_tokens(end) != config["append_token"]:
                raise ValueError("End-of-text token missing from tokenizer")
            for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
                ids.append(end)
                mask.append(1)
        inputs = self.tokenizer.pad(batch, padding=True, return_tensors="pt").to(self.device)
        inputs["position_ids"] = (inputs["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda",
        ):
            hidden = self.model(**inputs).last_hidden_state
            vectors = self.functional.normalize(hidden[:, -1], dim=1)
        return vectors.float().cpu().numpy()
