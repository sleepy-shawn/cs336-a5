from cs336_alignment.grpo_training_step_standard_on_policy import grpo_train_step
from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.compute_rollout_rewards import compute_rollout_rewards
from cs336_alignment.get_response_log_probs import get_response_log_probs
from cs336_alignment.tokenize_prompt_and_output import tokenize_prompt_and_output
from collections import defaultdict
import swanlab as wandb
import json
import random
import torch
import argparse



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-gpu", type=int, required=True)
    parser.add_argument("--vllm-gpu", type=int, required=True)
    parser.add_argument("--algorithm", type=str, required=True)

    args = parser.parse_args()

    seed = args.seed
    train_gpu = args.train_gpu
    vllm_gpu = args.vllm_gpu
    algorithm = args.algorithm

    random.seed(seed)
    train_path = "data/gsm8k/train.jsonl"
    val_path = "data/gsm8k/test.jsonl"
    prompt_path = "cs336_alignment/prompts/r1_zero.prompt"
    model_path = "/data1/huggingface_model/OLMo-2-0425-1B"
    output_dir = f"/data1/cs336_checkpoints/assignment5/algorithm{algorithm}/seed{seed}"

    with open(prompt_path, "r", encoding="utf-8") as f:
        zero_shot_prompt = f.read()
    policy, tokenizer = get_model_and_tokenizer(
        model_path,
        device = f"cuda:{train_gpu}"
    )
    tokenizer.padding_side = "right"
    vllm_server = VLLMServer(model_id=model_path,gpu=vllm_gpu)
    vllm_server.start()
    vllm_server.init_weight_sync(policy_device=f"cuda:{train_gpu}")

    n_training_examples = 6400
    n_val_examples = 1024 
    num_rollout_steps = 200
    learning_rate = 1e-5

    group_size = 8
    
    sampling_temperature = 1.0
    sampling_max_tokens = 512
    max_grad_norm = 1.0
    reward_fn = r1_zero_reward_fn
    advantage_eps = 1e-6
    microbatch_size = 4


    # RFT verision
    if algorithm == "RFT":
        rollout_batch_size = 256
        train_batch_size = 256
        gradient_accumulation_steps = 64
        baseline = "none" 
        advantage_normalizer = "none"
        loss_normalization = "constant"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "none"
        cliprange = None

    # GRPO constant version
    if algorithm == "GRPO":
        rollout_batch_size = 256
        train_batch_size = 256
        gradient_accumulation_steps = 64
        baseline = "mean" 
        advantage_normalizer = "std"
        loss_normalization = "constant"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "none"
        cliprange = None

    # Dr GRPO version
    if algorithm == "Dr GRPO":
        rollout_batch_size = 256
        train_batch_size = 256
        gradient_accumulation_steps = 64
        baseline = "mean" 
        advantage_normalizer = "none"
        loss_normalization = "constant"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "none"
        cliprange = None

    # MAX RL version
    if algorithm == "MAX RL":
        rollout_batch_size = 256
        train_batch_size = 256
        gradient_accumulation_steps = 64
        baseline = "mean" 
        advantage_normalizer = "mean"
        loss_normalization = "constant"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "none"
        cliprange = None

    # Off policy naive
    if algorithm == "Off policy naive":
        rollout_batch_size = 256
        train_batch_size = 8
        gradient_accumulation_steps = 2
        baseline = "mean" 
        advantage_normalizer = "std"
        loss_normalization = "sequence"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "none" 
        cliprange = None

    # No Clip GRPO
    if algorithm == "No Clip":
        rollout_batch_size = 256
        train_batch_size = 8
        gradient_accumulation_steps = 2
        baseline = "mean" 
        advantage_normalizer = "std"
        loss_normalization = "sequence"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "noclip" 
        cliprange = None

    # Clip GRPO
    if algorithm == "Clip":
        rollout_batch_size = 256
        train_batch_size = 8
        gradient_accumulation_steps = 2
        baseline = "mean" 
        advantage_normalizer = "std"
        loss_normalization = "sequence"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "grpo" 
        cliprange = 0.2
    
    # Clip GSPO
    if algorithm == "GSPO":
        rollout_batch_size = 256
        train_batch_size = 8
        gradient_accumulation_steps = 2
        baseline = "mean" 
        advantage_normalizer = "std"
        loss_normalization = "sequence"
        normalization_constant = train_batch_size * sampling_max_tokens
        importance_reweighting_method = "gspo" 
        cliprange = 3e-4

    

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0
    )
    n_prompts = rollout_batch_size // group_size

    train_sampling_params = {
        "temperature" : sampling_temperature,
        "max_tokens" : sampling_max_tokens,
        "n" : group_size,
        "seed" : seed,
        "stop" : ["</answer>"],
        "include_stop_str_in_output" : True,
    }
    val_sampling_params = {
        "temperature" : sampling_temperature,
        "max_tokens" : sampling_max_tokens,
        "n" : 1,
        "seed" : 100,
        "stop" : ["</answer>"],
        "include_stop_str_in_output" : True,
    }

    
    wandb.init(
        project = "cs336-alignment-grpo",
        experiment_name = f"algorithm-{algorithm}-seed{seed}",
        config = {
            "learning_rate" : learning_rate,
            "group_size" : group_size,
            "train_batch_size" : train_batch_size,
            "gradient_accumulation_steps" : gradient_accumulation_steps,
            "seed":seed,
        }
    )

    with open(train_path, "r", encoding="utf-8") as f:
        train_dataset = [json.loads(line) for line in f]
    train_dataset = random.sample(train_dataset, n_training_examples)

    with open(val_path, "r", encoding="utf-8") as f:
        val_dataset = [json.loads(line) for line in f]

    val_dataset = random.Random(100).sample(val_dataset, n_val_examples)
    val_prompts = [zero_shot_prompt.format(question = p["question"]) for p in val_dataset]
    val_answers = [p["answer"].split("####")[-1].strip() for p in val_dataset]


    for step in range (num_rollout_steps):
        start = step * n_prompts
        train_batch = train_dataset[start : start + n_prompts]
        prompts = [zero_shot_prompt.format(question = p["question"]) for p in train_batch]
        answers = [p["answer"].split("####")[-1].strip() for p in train_batch]
        repeated_prompts = [p for p in prompts for _ in range(group_size)]
        repeated_ground_truths = [a for a in answers for _ in range(group_size)]
        
        vllm_server.sync_policy_weights(policy)

        # Generate rollouts 
        completions = vllm_server.generate_completions(
            prompts,
            sampling_params=train_sampling_params,
            batch_size = 32,
        )
        rollout_responses = [completion.text for completion in completions]

        if importance_reweighting_method != "none":
            with torch.no_grad():
                tokenize_result = tokenize_prompt_and_output(
                    repeated_prompts,
                    rollout_responses,
                    tokenizer,
                )
                input_ids = tokenize_result["input_ids"].to(policy.device)
                labels = tokenize_result["labels"].to(policy.device)
                old_log_probs = []
                for i in range (0, len(input_ids), microbatch_size):
                    input_microbatch = input_ids[i : i + microbatch_size]
                    labels_microbatch = labels[i : i + microbatch_size]
                    old_log_prob = get_response_log_probs(
                        policy,
                        input_microbatch,
                        labels_microbatch,
                        return_token_entropy=False
                    )["log_probs"]
                    old_log_probs.append(old_log_prob)
                old_log_probs = torch.cat(old_log_probs, dim=0)   
        else:
            old_log_probs = None

        
        num_train_batches = rollout_batch_size // train_batch_size
        step_metadata = defaultdict(float)
        for i in range (0, rollout_batch_size, train_batch_size):
            if old_log_probs is not None:
                sliced_old_log_probs = old_log_probs[i : i + train_batch_size]
            else:
                sliced_old_log_probs = None

            # GRPO Training step  
            loss, metadata = grpo_train_step(
                policy,
                tokenizer,
                optimizer,
                gradient_accumulation_steps,
                max_grad_norm,
                reward_fn,
                repeated_prompts[i : i + train_batch_size],
                rollout_responses[i : i + train_batch_size],
                repeated_ground_truths[i : i + train_batch_size],
                group_size,
                baseline,
                advantage_eps,
                advantage_normalizer,
                importance_reweighting_method,
                sliced_old_log_probs,
                cliprange,
                loss_normalization,
                normalization_constant
            )

            token_count = metadata["token_count"]
            for k, v in metadata.items():
                if k == "token_entropy":
                    if token_count == 0:
                        continue
                    step_metadata[k] += v * token_count
                elif k not in ("token_entropy", "clip_count", "token_count"):
                    step_metadata[k] += v / num_train_batches
                else:
                    step_metadata[k] += v

        step_metadata["token_entropy"] = step_metadata["token_entropy"] / step_metadata["token_count"].clamp_min(1)
        step_metadata["clip_fraction"] = step_metadata["clip_count"] / step_metadata["token_count"].clamp_min(1)

        log_dict = {
            f"train/{k}": v for k, v in step_metadata.items()
        }
        if (step + 1) % 10 == 0:
            vllm_server.sync_policy_weights(policy)
            val_completions = vllm_server.generate_completions(
                val_prompts,
                sampling_params=val_sampling_params,
                batch_size = 128,
            )
            val_rollout_responses = [val_completion.text for val_completion in val_completions]
            val_rewards, val_metadata = compute_rollout_rewards(
                reward_fn,
                val_rollout_responses,
                val_answers,
            )
            avg_response_lengths = sum(len(c.token_ids) for c in val_completions) / len(val_completions)
            log_dict["val/avg_response_length"] = avg_response_lengths
            log_dict.update({f"val/{k}" : v for k, v in val_metadata.items()})

        if (step + 1) % 40 == 0:
            table = wandb.echarts.Table()
            headers = ["prompt", "response", "ground_truth", "reward"]
            rows= []
            
            for prompt, response, gt in zip(
                repeated_prompts, rollout_responses, repeated_ground_truths, strict = True,
            ):
                reward = reward_fn(response, gt)["reward"]
                rows.append([prompt, response, gt, reward])
            table.add(headers, rows)
            log_dict["train/generations"] = table
        wandb.log(log_dict, step = step + 1,)

    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    wandb.finish()
    vllm_server.stop()
        



