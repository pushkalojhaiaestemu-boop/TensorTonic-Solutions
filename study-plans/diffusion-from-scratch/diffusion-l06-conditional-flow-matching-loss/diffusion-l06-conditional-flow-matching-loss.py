import torch

def flow_matching_loss(x_data: torch.Tensor, x_noise: torch.Tensor, t: torch.Tensor, weight: torch.Tensor, time_weight: torch.Tensor, bias: torch.Tensor) -> dict:
    """
    Returns a dict with "x_t", "target", "per_sample_loss" (tensors) and "loss" (Python float).
    """
    # pass
    t = t.unsqueeze(-1)
    opp_t = 1-t
    xt = opp_t*x_data + t*x_noise
    u = x_noise - x_data
    time_weight = time_weight.unsqueeze(-1)
    v = xt@weight + t@time_weight.T + bias 
    # per_sample_loss = torch.mean(torch.sum(v-u))
    D = x_data.shape[1]
    loss = torch.zeros(len(v), dtype = x_data.dtype, device = x_data.device)
    for i in range(len(v)):
        loss[i] = torch.sum((v[i] - u[i])**2)/D
    
    print("xt:", xt.shape)
    print("weight:", weight.shape)
    print("t:", t.shape)
    print("time_weight:", time_weight.shape)
    print("bias:", bias.shape)
    print("xt @ weight:", (xt @ weight).shape)
    print("t @ time_weight.T:", (t @ time_weight.T).shape)
    print(f"v: {v.shape}")
    print(f"u: {u.shape}")
        

    return {"x_t": xt, "target": u, "per_sample_loss": loss, "loss": float(torch.mean(loss))}
