import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    h_i = inputs
    L = torch.zeros((), dtype=inputs.dtype, device=inputs.device)
    pl_hist = []

    for i in range(steps):
        h_i = inputs
        prev_acts = [inputs]

        for W, b in zip(weights, biases):
            h_ni = h_i @ W.T + b
            h_i = torch.tanh(h_ni)
            prev_acts.append(h_i)

        L = torch.sum((h_i.squeeze(-1) - targets) ** 2)
        pl_hist.append(L.clone())

        delta = 2 * (h_i - targets.reshape(-1, 1)) * (1 - h_i**2)

        grad_ws = [None] * len(weights)
        grad_bs = [None] * len(biases)

        for l in reversed(range(len(weights))):
            grad_ws[l] = delta.T @ prev_acts[l]
            grad_bs[l] = delta.sum(dim=0)

            if l > 0:
                delta = (delta @ weights[l]) * (1 - prev_acts[l]**2)

        weights = [W - learning_rate * dW for W, dW in zip(weights, grad_ws)]
        biases = [b - learning_rate * db for b, db in zip(biases, grad_bs)]

    h_i = inputs
    for W, b in zip(weights, biases):
        h_i = torch.tanh(h_i @ W.T + b)

    p = h_i.squeeze(-1)
    L = torch.sum((p - targets) ** 2)

    return (p, L, weights, biases, pl_hist)