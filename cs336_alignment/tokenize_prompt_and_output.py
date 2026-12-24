from transformers import PreTrainedTokenizerBase
from torch.nn.utils.rnn import pad_sequence
import torch
from torch import Tensor

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    
    prompt_token_ids = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"] # list[list[int]]
    output_token_ids = tokenizer(output_strs, add_special_tokens=False)["input_ids"] # list[list[int]]
    concat_ids = [p + o for p, o in zip (prompt_token_ids, output_token_ids, strict=True)] # list[list[int]]
    padded = tokenizer.pad(
        {"input_ids" : concat_ids},
        padding=True,
        return_tensors="pt"
    ) 
    padded_ids = padded["input_ids"] # Shape [batch_size, max_seq_len]
    response_mask = [[0] * len(p) + [1] * len(o) for p, o in zip(prompt_token_ids, output_token_ids)] # list[list[int]]
    response_mask = pad_sequence(
        [torch.tensor(m, dtype= torch.bool) for m in response_mask],
        batch_first = True,
        padding_value = 0,
    ) # Shape [batch_size, max_seq_len]

    input_ids = padded_ids[:, : -1]
    labels = padded_ids[:, 1 : ]
    response_mask = response_mask[:, 1:] # mask aligned with labels

    return {
        "input_ids" : input_ids,
        "labels" : labels,
        "response_mask" : response_mask,
    }


