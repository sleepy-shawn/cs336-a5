import torch
from typing import Literal

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    # First averaging within each sequence
    # Then averaging across sequences
    mask = mask.bool()
    token_with_loss = torch.where(mask, per_token_policy_gradient_loss, 0)
    if loss_normalization == "sequence":
        norm_factor = 1 / torch.sum(mask, dim=-1).clamp_min(1)
        sequence_token_loss = torch.sum(token_with_loss, dim = -1) * norm_factor
        loss = torch.mean(sequence_token_loss, dim = -1)
    else:
        
        sequence_token_loss = torch.sum(token_with_loss, dim = -1) / normalization_constant
        loss = torch.sum(sequence_token_loss, dim = -1)
    
    return loss