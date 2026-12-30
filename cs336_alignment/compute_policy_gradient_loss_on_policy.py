import torch
from typing import Literal

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None, # For GsPO
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    # raw_rewards_or_advantages: shape(batch_size, ) or (batch_size, 1)
    # policy_log_probs shape(batch_size, sequence_length)
    # returns per_token_polict_gradient_loss  shape (batch_size, sequence_length)
    metadata = {}
    raw_rewards_or_advantages = raw_rewards_or_advantages.reshape(-1, 1)

    
    if importance_reweighting_method in ("noclip","grpo"):
        importance_weights = torch.exp(policy_log_probs - old_log_probs)
        if importance_reweighting_method == "noclip":
            per_token_policy_gradient_loss = -(raw_rewards_or_advantages * importance_weights)
        
        else:
            clip_importance_weight = torch.clamp(importance_weights, 1 - cliprange, 1 + cliprange)
            per_token_policy_gradient_loss = -torch.minimum(raw_rewards_or_advantages * importance_weights, raw_rewards_or_advantages * clip_importance_weight)
            clip_mask = clip_importance_weight * raw_rewards_or_advantages < importance_weights * raw_rewards_or_advantages
            if response_mask is None:
                metadata['clip_count'] = torch.sum(clip_mask)
            else:
                metadata['clip_count'] = torch.sum(clip_mask & response_mask)

    elif importance_reweighting_method == "gspo":
        sequence_length = torch.sum(response_mask, dim = -1, keepdim=True)
        policy_log_probs = policy_log_probs * response_mask
        old_log_probs = old_log_probs * response_mask

        sequence_importance_weights = torch.exp(torch.sum((policy_log_probs - old_log_probs), dim = -1, keepdim=True) /sequence_length.clamp_min(1))

        clip_importance_weight = torch.clamp(sequence_importance_weights, 1 - cliprange, 1 + cliprange)
        per_token_policy_gradient_loss = -torch.minimum(raw_rewards_or_advantages * sequence_importance_weights, raw_rewards_or_advantages * clip_importance_weight)

        clip_mask = clip_importance_weight * raw_rewards_or_advantages < sequence_importance_weights * raw_rewards_or_advantages
        clip_count = torch.sum(clip_mask & response_mask) 
        metadata['clip_count'] = clip_count
        per_token_policy_gradient_loss = per_token_policy_gradient_loss.expand_as(policy_log_probs) # corrsponding to sequence normalization
    else: # On policy 
        per_token_policy_gradient_loss = -(raw_rewards_or_advantages * policy_log_probs)
    return (per_token_policy_gradient_loss, metadata)