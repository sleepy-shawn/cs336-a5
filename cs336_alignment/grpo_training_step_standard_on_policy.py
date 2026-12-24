import torch
from typing import Literal, Callable
from transformers import PreTrainedTokenizerBase
from torch.nn.utils import clip_grad_norm_

def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    
    from cs336_alignment.compute_policy_gradient_loss_on_policy import compute_policy_gradient_loss
    from cs336_alignment.compute_group_normalized_rewards_grpo import compute_group_normalized_rewards_grpo
    from cs336_alignment.compute_rollout_rewards import compute_rollout_rewards
    from cs336_alignment.tokenize_prompt_and_output import tokenize_prompt_and_output
    from cs336_alignment.aggregate_loss_across_microbatch_sequence import aggregate_loss_across_microbatch
    from cs336_alignment.get_response_log_probs import get_response_log_probs
   

    tokenize_result = tokenize_prompt_and_output(
        repeated_prompts,
        rollout_responses,
        tokenizer,
    )
    input_ids = tokenize_result["input_ids"]
    labels = tokenize_result["labels"]
    response_mask = tokenize_result['response_mask']

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn,
        rollout_responses,
        repeated_ground_truths
    )

    mean_total_reward = reward_metadata["mean_total_reward"]
    mean_answer_reward = reward_metadata["mean_answer_reward"]
    mean_format_reward = reward_metadata["mean_format_reward"]

    advantages, norm_reward_metadata = compute_group_normalized_rewards_grpo(
        raw_rewards,
        group_size,
        baseline,
        advantage_eps,
        advantage_normalizer,
    )



    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    advantages = advantages.to(device)
    response_mask = response_mask.to(device)
    total_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32, requires_grad=False)
    total_entropy = 0

    # Micro batch loop
    microbatch_size = len(input_ids) // gradient_accumulation_steps
    for i in range (0, len(input_ids), microbatch_size):
        input_microbatch = input_ids[i : i + microbatch_size]
        labels_microbatch = labels[i : i + microbatch_size]
        response_mask_microbatch = response_mask[i : i + microbatch_size]
        advantages_microbatch = advantages[i : i + microbatch_size]


        log_prob_dicts = get_response_log_probs(
            model,
            input_microbatch,
            labels_microbatch,
            return_token_entropy=True
        )

        log_probs = log_prob_dicts["log_probs"]
        token_entropy = log_prob_dicts["token_entropy"]
        total_entropy += torch.sum((token_entropy.detach() * response_mask_microbatch))


        per_token_policy_gradient_loss, compute_loss_metadata = compute_policy_gradient_loss(
            advantages_microbatch,
            log_probs,
            importance_reweighting_method,
            old_log_probs,
            cliprange,
            response_mask_microbatch,
        )

        
        loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss,
            response_mask_microbatch,
            loss_normalization,
            normalization_constant
        )

        loss = loss * (len(input_microbatch)) / len(input_ids)
        total_loss += loss.detach()
        loss.backward()


    grad_norm = clip_grad_norm_(
        model.parameters(),
        max_norm=max_grad_norm if max_grad_norm is not None else float('inf')
    )

    optimizer.step()
    optimizer.zero_grad()

    total_tokens = torch.sum(response_mask).item()
    token_entropy = total_entropy / total_tokens

    metadata = {
        "loss" : total_loss,
        "token_entropy" : token_entropy,
        "mean_total_reward" : mean_total_reward,
        "mean_answer_reward" : mean_answer_reward,
        "mean_format_reward" : mean_format_reward,
        "grad_norm" : grad_norm.detach(),
    }
    return (total_loss, metadata)


