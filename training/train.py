"""Train a Skill-Venus embedding model for skill retrieval."""
import argparse
import math
import os
from pathlib import Path

from skill_venus_training.data import TrainingData, load_skillret, load_utility, prepare_passages, schedule


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("0.6b", "4b", "8b"), required=True)
    parser.add_argument("--base-model", required=True, help="Path to the matching local Qwen3-Embedding model")
    parser.add_argument("--training-data", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--passages", type=Path, help="Training passages (default: passages.jsonl.gz under --training-data)")
    source.add_argument("--corpus", type=Path, help="Read passage text from a raw corpus JSONL instead")
    parser.add_argument("--skillret-queries", type=Path)
    parser.add_argument("--skillret-skills", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.skillret_queries is None) != (args.skillret_skills is None):
        parser.error("Provide both SkillRet input files to enable mixed-source training")
    args.passages = args.passages or args.corpus or args.training_data / "passages.jsonl.gz"
    if not args.passages.is_file():
        parser.error(f"Passage file not found: {args.passages}")
    return args


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist
    from transformers import get_linear_schedule_with_warmup, set_seed
    from skill_venus_training.loss import MaskedCachedLoss
    from skill_venus_training.model import (
        QUERY_PREFIX, average_gradients, export_model, load_encoder, select_microbatch,
    )

    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    if args.global_batch_size < max(2, world) or args.global_batch_size % world:
        raise ValueError("Global batch size must be a multiple of the number of ranks and at least two")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    queries, targets = load_utility(args.training_data)
    skillret_rows, skillret_passages = load_skillret(args.skillret_queries, args.skillret_skills)
    plan = schedule(len(targets), len(skillret_rows), world, args.global_batch_size, args.seed)
    passages = args.output / "passages.sqlite3"
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        prepare_passages(passages, args.passages, queries, targets)
    dist.barrier()

    data = TrainingData(queries, targets, passages, skillret_rows, skillret_passages, args.seed)
    try:
        encoder, model = load_encoder(args.size, args.base_model, device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(0.1 * len(plan)), len(plan))
        loss_fn = MaskedCachedLoss(model, mini_batch_size=8, gather_across_devices=True)

        for step, (source, indices) in enumerate(plan, 1):
            local_size = len(indices) // world
            if source == "skillret" and len(indices) < 2:
                raise ValueError("A SkillRet batch needs at least two targets")
            rows = [data.row(source, idx) for idx in indices[rank * local_size:(rank + 1) * local_size]]
            columns = [[QUERY_PREFIX + row["query"] for row in rows]]
            columns.extend([row["texts"][j] for row in rows] for j in range(len(rows[0]["texts"])))
            features = []
            for index, column in enumerate(columns):
                encoder.max_seq_length = 512 if source == "utility" and index == 0 else 8192
                tokens = encoder.tokenize(column)
                features.append({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tokens.items()})
            loss_fn.mini_batch_size = select_microbatch(features, args.size, device)
            loss_fn.scale = 1 / (0.02 if source == "utility" else 0.05)
            loss_fn.set_rows(rows)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(features, None)
                loss.backward()
            if args.size == "0.6b":
                average_gradients(model)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            else:
                norm = model.clip_grad_norm_(1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError(f"Non-finite gradient at step {step}")
            optimizer.step()
            scheduler.step()
            if rank == 0:
                print(f"{step}/{len(plan)} {source} loss={loss.item():.5f}", flush=True)
            if args.size != "0.6b" and step % 10 == 0:
                torch.cuda.empty_cache()

        export_model(args.size, encoder, model, args.output / "E1", len(plan), args.global_batch_size)
    finally:
        data.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
