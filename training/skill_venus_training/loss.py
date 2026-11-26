"""Cached contrastive loss with cross-rank candidates and known-positive masking."""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from torch.distributed.nn.functional import all_gather


class MaskedCachedLoss(CachedMultipleNegativesRankingLoss):
    def set_rows(self, local_rows):
        blocks = [None] * dist.get_world_size()
        dist.all_gather_object(blocks, [(row["docids"], set(row["positive_ids"])) for row in local_rows])
        rows = [row for block in blocks for row in block]
        group = len(rows[0][0])
        candidate_ids = [ids[column] for column in range(group) for ids, _ in rows]
        device = next(self.model.parameters()).device
        self.targets = torch.arange(len(local_rows), device=device) + dist.get_rank() * len(local_rows)
        masks = [
            [candidate in positives for candidate in candidate_ids]
            for _, positives in blocks[dist.get_rank()]
        ]
        self.mask = torch.tensor(masks, dtype=torch.bool, device=device)
        local_indices = torch.arange(len(local_rows), device=device)
        if not self.mask[local_indices, self.targets].all():
            raise ValueError("Every target must appear in its known-positive mask")
        self.mask[local_indices, self.targets] = False
        if not ((~self.mask).sum(1) >= 2).all():
            raise ValueError("A training row has no usable negatives")

    def calculate_loss(self, reps, with_backward=False):
        queries = torch.cat(reps[0])
        documents = torch.cat([torch.cat(all_gather(torch.cat(column))) for column in reps[1:]])
        scores = self.similarity_fct(queries.float(), documents.float()) * self.scale
        loss = F.cross_entropy(scores.masked_fill(self.mask, -torch.inf), self.targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite contrastive loss")
        if with_backward:
            loss.backward()
            return loss.detach()
        return loss
