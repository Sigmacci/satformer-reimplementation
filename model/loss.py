"""Multi-task loss for SATformer (Eqs. 5, 6, 7 in the paper)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch


class SATformerLoss(nn.Module):
    def __init__(self, p_clause: float = 1.0, p_sat: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.p_clause = p_clause
        self.p_sat = p_sat
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        y_sat_logit: torch.Tensor,
        clause_logits: torch.Tensor,
        clause_mask: torch.Tensor,
        batch,
    ):
        targets_sat = batch.y.float().view(-1)
        loss_sat = self.bce(y_sat_logit, targets_sat)

        loss_clause = y_sat_logit.new_tensor(0.0)
        if hasattr(batch, "unsat_core") and batch.unsat_core is not None and self.p_clause > 0:
            is_clause = batch.gate_type == 2
            clause_batch = batch.batch[is_clause]
            core_dense, _ = to_dense_batch(batch.unsat_core.float(), clause_batch)

            core_sum = (core_dense * clause_mask.float()).sum(dim=1, keepdim=True)
            has_core = (core_sum.squeeze(-1) > 0) & (targets_sat < 0.5)

            if has_core.any():
                y_star = core_dense[has_core] / core_sum[has_core].clamp_min(self.eps)  # [B_c, L]
                masked_logits = clause_logits[has_core].masked_fill(~clause_mask[has_core], float("-inf"))
                log_y = F.log_softmax(masked_logits, dim=-1)

                kl_terms = torch.where(
                    y_star > 0,
                    y_star * (torch.log(y_star.clamp_min(self.eps)) - log_y),
                    torch.zeros_like(y_star),
                )
                kl_per_graph = kl_terms.sum(dim=-1)
                loss_clause = kl_per_graph.mean()

                total_loss = (self.p_clause * loss_clause + self.p_sat * loss_sat) / (self.p_clause + self.p_sat)
                return total_loss, loss_sat, loss_clause

        return loss_sat, loss_sat, loss_clause
