"""Token-level and user-level mean pooling. Gradients flow through both.

Token level:  z_c = sum_t(m_ct * h_ct) / sum_t(m_ct)        (content positions only)
User level:   u_i = sum_c(n_c * z_c) / sum_c(n_c)           (chunks c of user i)

``n_c`` is the number of original content tokens in chunk c. Every content token
of a user therefore has equal weight, so a two-stage mean equals one mean over
all of that user's content tokens. A user is still one statistical and training
example, whatever the number of tokens or chunks.

Sums are accumulated in at least float32.
"""

from __future__ import annotations

import torch


def masked_mean_pool(hidden_states: torch.Tensor, pooling_mask: torch.Tensor) -> torch.Tensor:
    """[C, L, D] and [C, L] -> [C, D]."""
    if hidden_states.ndim != 3 or pooling_mask.shape != hidden_states.shape[:2]:
        raise ValueError("expected hidden_states [C, L, D] and pooling_mask [C, L]")
    if not bool(((pooling_mask == 0) | (pooling_mask == 1)).all()):
        raise ValueError("pooling_mask must contain only 0 and 1")
    mask = pooling_mask.to(hidden_states.device).bool()
    counts = mask.sum(dim=1)
    if not bool((counts > 0).all()):
        raise ValueError("every chunk needs at least one content position")
    values = hidden_states.to(torch.promote_types(hidden_states.dtype, torch.float32))
    # masked_fill (not multiplication) so excluded positions cannot leak NaN or Inf.
    summed = values.masked_fill(~mask.unsqueeze(-1), 0.0).sum(dim=1)
    return summed / counts.unsqueeze(-1).to(summed.dtype)


def weighted_user_pool(
    chunk_representations: torch.Tensor,
    chunk_to_user: torch.Tensor,
    content_token_count: torch.Tensor,
    num_users: int,
) -> torch.Tensor:
    """[C, D], [C], [C] -> [B, D], weighting each chunk by its content tokens."""
    if chunk_representations.ndim != 2:
        raise ValueError("chunk_representations must have shape [C, D]")
    chunks = chunk_representations.shape[0]
    if chunk_to_user.shape != (chunks,) or content_token_count.shape != (chunks,):
        raise ValueError("chunk_to_user and content_token_count must have shape [C]")
    if type(num_users) is not int or num_users < 1:
        raise ValueError("num_users must be a positive int")
    if chunk_to_user.dtype != torch.long:
        raise ValueError("chunk_to_user must be a long tensor")
    device = chunk_representations.device
    owners = chunk_to_user.to(device)
    if not bool(((owners >= 0) & (owners < num_users)).all()):
        raise ValueError("chunk_to_user contains an index outside [0, num_users)")
    values = chunk_representations.to(torch.promote_types(chunk_representations.dtype, torch.float32))
    weights = content_token_count.to(device).to(values.dtype)
    if not bool((torch.isfinite(weights) & (weights > 0)).all()):
        raise ValueError("content token counts must be finite and positive")
    totals = values.new_zeros(num_users).index_add(0, owners, weights)
    if not bool((totals > 0).all()):
        raise ValueError("every user needs at least one chunk")
    summed = values.new_zeros(num_users, values.shape[1]).index_add(0, owners, values * weights.unsqueeze(-1))
    return summed / totals.unsqueeze(-1)
