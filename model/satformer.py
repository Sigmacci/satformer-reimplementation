"""Full SATformer model combining GNNClauseEncoder and HierarchicalClauseTransformer."""

import torch.nn as nn

from model.gnn_encoder import GNNClauseEncoder
from model.transoformer_encoder import HierarchicalClauseTransformer


class SATformer(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        d_ff: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        gnn_rounds: int = 10,
        window_size: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gnn = GNNClauseEncoder(d_model=d_model, num_rounds=gnn_rounds)
        self.hierarchical_transformer = HierarchicalClauseTransformer(
            num_levels=num_levels,
            d_model=d_model,
            d_ff=d_ff,
            num_heads=num_heads,
            dropout=dropout,
            window_size=window_size,
        )

    def forward(self, data):
        clause_seq, clause_mask = self.gnn(data)
        y_sat_logit, clause_logits, attn_maps = self.hierarchical_transformer(clause_seq, clause_mask)
        return y_sat_logit, clause_logits, clause_mask, attn_maps
