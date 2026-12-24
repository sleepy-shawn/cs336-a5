from cs336_alignment.vllm_utils import VLLMServer
import json
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from collections import Counter



def reward_record(output_path, prompts, answers, sampling_params, reward_fn, vllm_server):
    completions = vllm_server.generate_completions(
        prompts,
        sampling_params=sampling_params,
        batch_size=None
    )
    counter = Counter()

    with open (output_path, "w", encoding="utf-8") as f:
        for i in range(len(completions)):
            response = completions[i].text
            ground_truth = answers[i]
            result = reward_fn(response = response, ground_truth=ground_truth, fast=True)
            format_reward = result['format_reward']
            answer_reward = result['answer_reward']
            if answer_reward == 1:
                counter["category_1"] += 1
            elif format_reward == 1:
                counter["category_2"] += 1
            else:
                counter["category_3"] += 1

            record = {
                "index" : i,
                "prompt" : prompts[i],
                'response' : response,
                "ground_truth" : ground_truth,
                "format_reward" : format_reward,
                "answer_reward" : answer_reward,
                "finish_reason" : completions[i].finish_reason,
            }
            record_json = json.dumps(record, ensure_ascii=False)
            f.write(record_json + "\n")
    print(f"output path is {output_path}, category 1 is {counter['category_1']}, category 2 is {counter[ 'category_2']}, categort 3 is {counter['category_3']}")
    

if __name__ == "__main__":
    dataset = "data/gsm8k/test.jsonl"
    model_id = "/data1/huggingface_model/OLMo-2-0425-1B"
    with open("cs336_alignment/prompts/r1_zero.prompt", "r", encoding="utf-8") as f:
        zero_shot_prompt = f.read()
    with open("cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt", "r", encoding="utf-8") as f:
        few_shot_prompt = f.read()
    with open("cs336_alignment/prompts/question_only.prompt", "r", encoding="utf-8") as f:
        question_only_prompt = f.read()

    question_only_prompts = []
    zero_shot_prompts = []
    few_shot_prompts = []
    answers = []

    with open(dataset, "r") as f:
        for line in f:
            line = json.loads(line)
            question = line['question']
            answer = line['answer'].split('####')[-1].strip()
            question_only_prompts.append(question_only_prompt.format(question = question))
            zero_shot_prompts.append(zero_shot_prompt.format(question = question))
            few_shot_prompts.append(few_shot_prompt.format(question = question))
            answers.append(answer)

    sampling_params = {}
    sampling_params["temperature"] = 1.0
    sampling_params["max_tokens"] = 512
    sampling_params['n'] = 1
    sampling_params['seed'] = 0

    vllm_server = VLLMServer(model_id=model_id)
    try:
        vllm_server.start()
        # Question only
        reward_record("question_only.jsonl", question_only_prompts, answers, sampling_params, question_only_reward_fn, vllm_server)
        # Zero-shot
        sampling_params['stop'] = ["</answer>"]
        sampling_params['include_stop_str_in_output'] = True
        reward_record("zero_shot.jsonl", zero_shot_prompts, answers, sampling_params, r1_zero_reward_fn, vllm_server)
        # Few-shot
        reward_record("few_shot.jsonl", few_shot_prompts, answers, sampling_params, r1_zero_reward_fn, vllm_server)

    finally:
        vllm_server.stop()

   