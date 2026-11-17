"""Model loading, distributed training, and Hugging Face export."""
import functools
import json
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullStateDictConfig,
    FullyShardedDataParallel,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

QUERY_PREFIX = (
    "Instruct: Given an agent's search query, retrieve skills that provide the knowledge "
    "or procedures needed to address it.\nQuery: "
)
BASE_MODELS = {
    "0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "4b": "Qwen/Qwen3-Embedding-4B",
    "8b": "Qwen/Qwen3-Embedding-8B",
}
DIMENSIONS = {"0.6b": 1024, "4b": 2560, "8b": 4096}
MICROBATCH = {"0.6b": 32, "4b": 32, "8b": 16}
TOKEN_BUDGET = {"4b": 147612, "8b": 85000}


class PackedEncoder(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.auto_model = AutoModel.from_pretrained(
            base_model, dtype=torch.float32, attn_implementation="flash_attention_2", local_files_only=True,
        )
        self.auto_model.config.use_cache = False
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, padding_side="left", local_files_only=True)
        self.end_token = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if self.end_token != 151643:
            raise ValueError("Unexpected Qwen end-of-text token")
        self.max_seq_length = 8192

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return SimpleNamespace(auto_model=self.auto_model, can_flatten_inputs=False)

    @property
    def device(self):
        return next(self.parameters()).device

    def tokenize(self, texts):
        batch = self.tokenizer(
            texts, add_special_tokens=False, truncation=True, max_length=self.max_seq_length - 2,
        )
        for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
            ids.append(self.end_token)
            mask.append(1)
        return self.tokenizer.pad(batch, padding=True, return_tensors="pt")

    def forward(self, features):
        mask = features["attention_mask"].bool()
        positions = (mask.long().cumsum(-1) - 1).clamp(min=0)
        output = self.auto_model(
            input_ids=features["input_ids"][mask].unsqueeze(0),
            position_ids=positions[mask].unsqueeze(0),
            use_cache=False,
        ).last_hidden_state
        last_tokens = mask.sum(1).cumsum(0) - 1
        return {"sentence_embedding": output[0, last_tokens].float()}


class ShardedEncoder(FullyShardedDataParallel):
    def __getitem__(self, index):
        return self.module[index]


def load_encoder(size, base_model, device):
    config = AutoConfig.from_pretrained(base_model, local_files_only=True)
    if config.model_type != "qwen3" or config.hidden_size != DIMENSIONS[size]:
        raise ValueError("Base model architecture or width does not match --size")
    if size == "0.6b":
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(
            base_model, device=str(device), local_files_only=True,
            model_kwargs={"attn_implementation": "flash_attention_2"},
        ).float()
        backbone = encoder[0].auto_model
        backbone.config.use_cache = False
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return encoder, encoder

    encoder = PackedEncoder(base_model).to(device)
    encoder.export_shapes = {name: tuple(tensor.shape) for name, tensor in encoder.auto_model.state_dict().items()}
    wrapped = ShardedEncoder(
        encoder,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32,
        ),
        auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer}),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True, device_id=device, limit_all_gathers=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
    )
    apply_activation_checkpointing(
        wrapped,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda module: isinstance(module, Qwen3DecoderLayer),
    )
    return encoder, wrapped


def select_microbatch(features, size, device):
    preferred = MICROBATCH[size]
    if size == "0.6b":
        return preferred
    lengths = [column["attention_mask"].sum(1).tolist() for column in features]
    choices = [chunk for chunk in (32, 16, 8) if chunk <= preferred]
    maxima = [
        max(sum(column[start:start + chunk]) for column in lengths for start in range(0, len(column), chunk))
        for chunk in choices
    ]
    tokens = torch.tensor(maxima, dtype=torch.int64, device=device)
    dist.all_reduce(tokens, op=dist.ReduceOp.MAX)
    for chunk, largest in zip(choices, tokens.tolist()):
        if largest <= TOKEN_BUDGET[size]:
            return chunk
    raise RuntimeError("Input exceeds the encoder token budget even at microbatch 8")


def average_gradients(model):
    """Preserve the 0.6B recipe's gradient averaging before clipping."""
    bucket = []
    elements = 0

    def reduce():
        flat = torch.cat([gradient.reshape(-1) for gradient in bucket])
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        offset = 0
        for gradient in bucket:
            count = gradient.numel()
            gradient.copy_(flat[offset:offset + count].view_as(gradient))
            offset += count

    for parameter in model.parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                raise RuntimeError("Missing gradient for a trainable parameter")
            bucket.append(parameter.grad)
            elements += parameter.numel()
            if elements >= 8_000_000:
                reduce()
                bucket, elements = [], 0
    if bucket:
        reduce()


def save_safetensors(state, directory):
    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors.torch import save_file

    directory.mkdir()
    layout = split_torch_state_dict_into_shards(state, max_shard_size=4 * 1024**3)
    for filename, names in layout.filename_to_tensors.items():
        part = {name: state[name].contiguous() for name in names}
        save_file(part, str(directory / filename), metadata={"format": "pt"})
    if layout.is_sharded:
        index = {"metadata": layout.metadata, "weight_map": layout.tensor_to_filename}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def export_model(size, encoder, model, output, steps, batch_size):
    rank = dist.get_rank()
    large = size != "0.6b"
    staging = output.with_suffix(".incomplete")
    if large:
        # Gather the full backbone without asking the wrapped module to save itself.
        config = FullStateDictConfig(offload_to_cpu=False, rank0_only=True)
        with FullyShardedDataParallel.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
            weights = model.state_dict()
        if rank == 0:
            state = {
                name.removeprefix("auto_model."): tensor.detach().cpu()
                for name, tensor in weights.items()
            }
            if {name: tuple(tensor.shape) for name, tensor in state.items()} != encoder.export_shapes:
                raise ValueError("Gathered weights do not match the original Qwen3 backbone")
            save_safetensors(state, staging)
            encoder.auto_model.config.save_pretrained(staging)
            encoder.tokenizer.save_pretrained(staging)
    elif rank == 0:
        encoder.max_seq_length = 8192
        encoder.prompts = {"query": QUERY_PREFIX, "document": ""}
        encoder.default_prompt_name = None
        encoder.save_pretrained(str(staging))

    if rank == 0:
        settings = {
            "base_model": BASE_MODELS[size],
            "checkpoint": {"epoch": 1, "step": steps, "utility_group_size": 8, "global_query_batch_size": batch_size},
            "embedding_dimension": DIMENSIONS[size],
            "query_prefix": QUERY_PREFIX,
            "document_format": "name | description | body",
            "strip_leading_yaml_frontmatter": True,
            "pooling": "last_non_padding_token",
            "normalize": True,
            "tokenization": {
                "padding_side": "left", "truncation_side": "right", "max_length": 8192,
                "apply_chat_template": False, "append_token": "<|endoftext|>" if large else None,
                "content_max_length": 8190 if large else 8192,
                **({"add_special_tokens": False} if large else {}),
            },
            "weight_dtype": "float32",
            "evaluation_autocast_dtype": "bfloat16",
        }
        (staging / "retrieval_config.json").write_text(json.dumps(settings, indent=2) + "\n")
        staging.rename(output)
    dist.barrier()
