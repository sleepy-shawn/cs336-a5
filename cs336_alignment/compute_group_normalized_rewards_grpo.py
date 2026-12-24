import torch
from typing import Literal


def compute_group_normalized_rewards_grpo(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean", # Type hint
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    # Raw rewards shape(rollout_batch_size, )
    mean_rewards = torch.mean(raw_rewards)
    std_rewards = torch.std(raw_rewards)
    grouped_rewards = raw_rewards.reshape(-1, group_size)
    if baseline == "mean" :
        grouped_baselines = torch.mean(grouped_rewards, dim=-1, keepdim=True)
    else:
        grouped_baselines = torch.zeros_like(grouped_rewards)

    if advantage_normalizer == "std":
        grouped_norms =  torch.std(grouped_rewards, dim = -1, unbiased=True, keepdim=True)
    else:
        grouped_norms = torch.ones_like(grouped_rewards)
    grouped_rewards = (grouped_rewards - grouped_baselines) / (grouped_norms + advantage_eps)
    rewards = grouped_rewards.reshape(-1)
    metadata = {
        "mean_rewards" : mean_rewards.item(),
        "std_rewards" : std_rewards.item(),
    }
    return (rewards, metadata)