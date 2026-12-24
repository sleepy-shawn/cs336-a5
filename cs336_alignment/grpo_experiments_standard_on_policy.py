from cs336_alignment.grpo_training_step_standard_on_policy import grpo_train_step
from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.compute_rollout_rewards import compute_rollout_rewards
import swanlab as wandb
import json
import random
import torch



if __name__ == "__main__":
    random.seed(100)
    train_path = "data/gsm8k/train.jsonl"
    val_path = "data/gsm8k/test.jsonl"
    prompt_path = "cs336_alignment/prompts/r1_zero.prompt"
    model_path = "/data1/huggingface_model/OLMo-2-0425-1B"

    with open(prompt_path, "r", encoding="utf-8") as f:
        zero_shot_prompt = f.read()
    policy, tokenizer = get_model_and_tokenizer(
        model_path,
        device = "cuda:0"
    )
    vllm_server = VLLMServer(model_id=model_path,gpu=1)
    vllm_server.start()
    vllm_server.init_weight_sync(policy_device="cuda:0")

    n_training_examples = 6400
    n_val_examples = 32 # 1024 in formal
    num_rollout_steps = 2 # 200 in formal
    learning_rate = 1e-5
    rollout_batch_size = train_batch_size = 256
    group_size = 8
    gradient_accumulation_steps = 64
    sampling_temperature = 1.0
    sampling_max_tokens = 512
    max_grad_norm = 1.0
    reward_fn = r1_zero_reward_fn
    baseline= "mean"
    advantage_eps = 1e-6
    advantage_normalizer = "std"
    importance_reweighting_method = "none"
    old_log_probs = None
    cliprange = None
    loss_normalization = "sequence"
    normalization_constant = None
    n_prompts = rollout_batch_size // group_size
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0
    )

    train_sampling_params = {
        "temperature" : sampling_temperature,
        "max_tokens" : sampling_max_tokens,
        "n" : 8,
        "seed" : 100,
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
        config = {
            "learning_rate" : learning_rate,
            "group_size" : group_size,
            "train_batch_size" : train_batch_size,
            "gradient_accumulation_steps" : gradient_accumulation_steps,
        }
    )

    with open(train_path, "r", encoding="utf-8") as f:
        train_dataset = [json.loads(line) for line in f]
    train_dataset = random.sample(train_dataset, n_training_examples)

    with open(val_path, "r", encoding="utf-8") as f:
        val_dataset = [json.loads(line) for line in f]
    val_dataset = random.sample(val_dataset, n_val_examples)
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

        # GRPO Training step  
        loss, metadata = grpo_train_step(
            policy,
            tokenizer,
            optimizer,
            gradient_accumulation_steps,
            max_grad_norm,
            reward_fn,
            repeated_prompts,
            rollout_responses,
            repeated_ground_truths,
            group_size,
            baseline,
            advantage_eps,
            advantage_normalizer,
            importance_reweighting_method,
            old_log_probs,
            cliprange,
            loss_normalization,
            normalization_constant
        )

        log_dict = {
            f"train/{k}": v for k, v in metadata.items()
        }
        if (step + 1) % 1 == 0:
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
            log_dict.update({f"val/{k}" : v for k, v in val_metadata.items()})

        if (step + 1) % 2 == 0:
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

    wandb.finish()
    vllm_server.stop()
        



