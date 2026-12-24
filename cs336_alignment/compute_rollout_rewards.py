from typing import Callable
import torch

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:

    # Rollout responses length = group_size * n_prompts_per_rollout_batch
    # Repeated ground truth length = rollout_batch_size
    # Result tensor shape (rollout_batch_size,) 
    mean_total_reward = 0
    mean_format_reward = 0
    mean_answer_reward = 0
    rollout_batch_size = len(repeated_ground_truths)

    raw_rewards = []

    for response, ground_truth in zip(rollout_responses, repeated_ground_truths, strict=True):
        reward_dict = reward_fn(response, ground_truth)
        reward = reward_dict['reward']
        mean_format_reward += reward_dict['format_reward']
        mean_answer_reward += reward_dict['answer_reward']
        mean_total_reward += reward
        raw_rewards.append(reward)

    mean_total_reward /= rollout_batch_size
    mean_answer_reward /= rollout_batch_size
    mean_format_reward /= rollout_batch_size

    metadata = {
        "mean_total_reward" : mean_total_reward,
        "mean_answer_reward" : mean_answer_reward,
        "mean_format_reward" : mean_format_reward,
    }

    raw_rewards = torch.tensor(raw_rewards, dtype=torch.float32)
    return (raw_rewards, metadata)
