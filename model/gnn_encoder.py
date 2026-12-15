"""GNN clause encoder built on BipartiteMessagePassing for PyG CNF graphs."""

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

from model.message_passing import BipartiteMessagePassing


class GNNClauseEncoder(nn.Module):
    """Encodes literal-clause bipartite CNF graphs into dense clause sequences.

    Expects graphs produced by ``utils.dataset_utils.cnf_parse_pyg`` where:
      - ``gate_type == 0``: positive literals (VAR)
      - ``gate_type == 1``: negative literals (NEGVAR)
      - ``gate_type == 2``: clauses (CLAUSE)
      - ``gate_type == 3``: primary output (PO)
    """

    def __init__(
        self,
        d_model: int,
        num_rounds: int = 8,
        var_type: int = 0,
        negvar_type: int = 1,
        clause_type: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_rounds = num_rounds
        self.var_type = var_type
        self.negvar_type = negvar_type
        self.clause_type = clause_type

        # Learnable initial embeddings for positive literals, negative literals, and clauses
        self.init_pos_lit = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.init_neg_lit = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.init_clause = nn.Parameter(torch.randn(1, d_model) * 0.02)

        # Shared recurrent message-passing layers (NeuroSAT-style)
        self.lit_to_clause = BipartiteMessagePassing(d_model)
        self.clause_to_lit = BipartiteMessagePassing(d_model)
        self.lit_flip_proj = nn.Linear(2 * d_model, d_model)

    def _build_negation_perm(self, gate_type: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Map each literal index to its negated counterpart within the same graph."""
        is_pos = gate_type == self.var_type
        is_neg = gate_type == self.negvar_type
        is_lit = is_pos | is_neg

        lit_types = gate_type[is_lit]
        lit_batch = batch[is_lit]
        n_lit = lit_types.size(0)

        # In cnf_parse_pyg, each graph stores n_vars VARs followed by n_vars NEGVARs.
        # Compute local offset within (batch, is_neg) to pair pos[i] <-> neg[i].
        perm = torch.arange(n_lit, device=gate_type.device)
        pos_indices = torch.where(lit_types == self.var_type)[0]
        neg_indices = torch.where(lit_types == self.negvar_type)[0]

        # pos_indices and neg_indices are ordered identically per graph in cnf_parse_pyg
        if pos_indices.numel() == neg_indices.numel() and torch.equal(
            lit_batch[pos_indices], lit_batch[neg_indices]
        ):
            perm[pos_indices] = neg_indices
            perm[neg_indices] = pos_indices
        return perm

    def forward(self, data):
        gate_type = data.gate_type
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, "batch") and data.batch is not None else torch.zeros_like(gate_type)

        is_pos = gate_type == self.var_type
        is_neg = gate_type == self.negvar_type
        is_lit = is_pos | is_neg
        is_clause = gate_type == self.clause_type

        # Re-index global node IDs -> compact local IDs for literals [0..N_lit) and clauses [0..N_clause)
        lit_global_to_local = torch.full((gate_type.size(0),), -1, dtype=torch.long, device=gate_type.device)
        clause_global_to_local = torch.full((gate_type.size(0),), -1, dtype=torch.long, device=gate_type.device)

        n_lits = int(is_lit.sum().item())
        n_clauses = int(is_clause.sum().item())
        lit_global_to_local[is_lit] = torch.arange(n_lits, device=gate_type.device)
        clause_global_to_local[is_clause] = torch.arange(n_clauses, device=gate_type.device)

        # Keep only literal -> clause edges
        src, dst = edge_index[0], edge_index[1]
        l2c_mask = is_lit[src] & is_clause[dst]
        edge_l2c = torch.stack([lit_global_to_local[src[l2c_mask]], clause_global_to_local[dst[l2c_mask]]], dim=0)
        edge_c2l = edge_l2c.flip(0)

        # Initialize literal and clause embeddings
        lit_types = gate_type[is_lit]
        h_lit = torch.where(
            (lit_types == self.var_type).unsqueeze(-1),
            self.init_pos_lit.expand(n_lits, -1),
            self.init_neg_lit.expand(n_lits, -1),
        )
        h_clause = self.init_clause.expand(n_clauses, -1).clone()

        neg_perm = self._build_negation_perm(gate_type, batch)

        # Recurrent bipartite message passing
        for _ in range(self.num_rounds):
            h_clause = self.lit_to_clause(h_lit, h_clause, edge_l2c)
            h_lit_msg = self.clause_to_lit(h_clause, h_lit, edge_c2l)
            h_lit = self.lit_flip_proj(torch.cat([h_lit_msg, h_lit[neg_perm]], dim=-1))

        # Convert sparse PyG clause nodes -> dense [B, max_clauses, d_model] + mask [B, max_clauses]
        clause_batch = batch[is_clause]
        clause_seq, clause_mask = to_dense_batch(h_clause, clause_batch)
        return clause_seq, clause_mask
