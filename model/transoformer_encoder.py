import torch
import torch.nn as nn
import torch.nn.functional as F

class ClauseTransformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        key_padding_mask = ~mask
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(
            h, h, h,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights

class HierarchicalClauseTransformer(nn.Module):
    def __init__(
        self,
        num_levels: int,
        d_model: int,
        d_ff: int,
        num_heads: int,
        dropout: float = 0.1,
        window_size: int = 3,
    ):
        super().__init__()
        self.L = num_levels
        self.w = window_size

        self.transformers = nn.ModuleList([
            ClauseTransformerLayer(d_model=d_model, n_heads=num_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(num_levels)
        ])

        self.group_linears = nn.ModuleList([
            nn.Linear(window_size * d_model, d_model)
            for _ in range(num_levels)
        ])

        # Eq. (12): Cat(F^0, F^1, ..., F^L, G^{L*}) -> (L + 2) * d_model (3-layer MLP)
        self.mlp_sat = nn.Sequential(
            nn.Linear((num_levels + 2) * d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, 1),
        )

        # Task-clause head: predicts per-clause importance logits from H_hat^1 (3-layer MLP)
        self.clause_head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, 1),
        )

    def _pad_to_window(self, x: torch.Tensor, mask: torch.Tensor):
        _, N, _ = x.shape
        pad_len = (self.w - (N % self.w)) % self.w
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
            mask = F.pad(mask, (0, pad_len), value=False)
        return x, mask
    
    def _masked_max_pool(self, x: torch.Tensor, mask: torch.Tensor):
        return x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        x:    [B, n_clauses, d_model]  (H^0 from GNN)
        mask: [B, n_clauses]           (True = valid clause)
        """
        level_features = []
        attn_maps = []
        n_orig = x.size(1)
        clause_logits = None
        level_features.append(self._masked_max_pool(x, mask))
        for l in range(self.L):
            x, mask = self._pad_to_window(x, mask)
            B, N, D = x.shape
            D_l = N // self.w  
            x_win = x.view(B * D_l, self.w, D)
            m_win = mask.view(B * D_l, self.w)

            valid_win = m_win.any(dim=1)
            if not valid_win.all():
                m_win = m_win.clone()
                m_win[~valid_win, 0] = True

            h_hat_win, attn_map = self.transformers[l](x_win, m_win)
            attn_maps.append(attn_map.view(B, D_l, -1, self.w, self.w))

            h_hat = h_hat_win.view(B, N, D)
            if l == 0:
                clause_logits = self.clause_head(h_hat[:, :n_orig, :]).squeeze(-1)  # [B, n_orig]
            level_features.append(self._masked_max_pool(h_hat, mask))

            h_hat_clean = h_hat.masked_fill(~mask.unsqueeze(-1), 0.0)
            g_next = self.group_linears[l](h_hat_clean.view(B, D_l, self.w * D)) 
            mask = mask.view(B, D_l, self.w).any(dim=2)
            x = g_next

        g_star = self._masked_max_pool(x, mask)
        sat_repr = torch.cat([*level_features, g_star], dim=-1)
        y_sat = self.mlp_sat(sat_repr).squeeze(-1) 
        return y_sat, clause_logits, attn_maps