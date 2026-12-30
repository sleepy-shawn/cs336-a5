import torch
from torch.nn.functional import log_softmax

def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
)-> dict[str, torch.Tensor]:
    # input_ids shape[B, L]
    outputs = model(input_ids=input_ids)
    logits = outputs.logits # B, L, V
    log_prob = log_softmax(logits, dim = -1, dtype=torch.float32)
    labels_log_prob = torch.gather(log_prob, dim = -1, index=labels.unsqueeze(-1)).squeeze(-1)
    if return_token_entropy:
        token_entropy = -(torch.exp(log_prob) * log_prob).sum(dim=-1)
        return {
            "log_probs" : labels_log_prob,
            "token_entropy" : token_entropy,
        }
    return {"log_probs" : labels_log_prob}