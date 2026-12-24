import torch
from typing import Literal

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    # raw_rewards_or_advantages: shape(batch_size, ) or (batch_size, 1)
    # policy_log_probs shape(batch_size, sequence_length)
    # returns per_token_polict_gradient_loss  shape (batch_size, sequence_length)
    metadata = {}
    raw_rewards_or_advantages = raw_rewards_or_advantages.reshape(-1, 1)

    per_token_policy_gradient_loss = -(raw_rewards_or_advantages * policy_log_probs)
    return (per_token_policy_gradient_loss, metadata)