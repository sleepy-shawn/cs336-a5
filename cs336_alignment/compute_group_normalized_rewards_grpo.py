import torch
from typing import Literal


def compute_group_normalized_rewards_grpo(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean", 
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    # Raw rewards shape(rollout_batch_size, )
    mean_rewards = torch.mean(raw_rewards)
    std_rewards = torch.std(raw_rewards)

    grouped_rewards = raw_rewards.reshape(-1, group_size)
    grouped_rewards_mean = torch.mean(grouped_rewards, dim = -1, keepdim=True)

    if baseline == "mean" :
        grouped_baselines = grouped_rewards_mean
    else:
        grouped_baselines = torch.zeros_like(grouped_rewards)

    grouped_rewards = grouped_rewards -  grouped_baselines

    if advantage_normalizer == "std":
        grouped_norms =  torch.std(grouped_rewards, dim = -1, unbiased=True, keepdim=True)
        grouped_rewards = grouped_rewards / (grouped_norms + advantage_eps)
    elif advantage_normalizer == "mean":
        grouped_baselines = grouped_rewards_mean
        grouped_rewards = grouped_rewards /  (grouped_rewards_mean + advantage_eps)
    
    rewards = grouped_rewards.reshape(-1)
    metadata = {
        "mean_rewards" : mean_rewards.item(),
        "std_rewards" : std_rewards.item(),
    }
    return (rewards, metadata)