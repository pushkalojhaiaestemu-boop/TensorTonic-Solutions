import torch

def min_snr_weighted_loss(per_sample_mse: torch.Tensor, timesteps: torch.Tensor, alpha_bars: torch.Tensor, gamma: float, prediction_type: str) -> dict:
    """
    Returns a dict with the per-sample "snr" and "weights" of shape (B,) and the weighted batch "loss" as a Python float.
    """
    # pass
    print(f"alpha_bars: {alpha_bars.shape}")
    alpha_ti = torch.tensor([alpha_bars[i] for i in timesteps])
    snr = torch.tensor([alpha_bar / (1-alpha_bar) for alpha_bar in alpha_ti])

    print(f"snr: {snr.shape}")

    # calc wi
    if prediction_type == 'epsilon':
        wi = torch.tensor([min(snri, gamma)/snri for snri in snr], dtype = per_sample_mse.dtype, device = per_sample_mse.device)
    elif prediction_type == 'x0':
        wi = torch.tensor([min(snri, gamma) for snri in snr],  dtype = per_sample_mse.dtype, device = per_sample_mse.device)
    elif prediction_type == 'v':
        wi = torch.tensor([min(snri, gamma) / (snri + 1) for snri in snr],  dtype = per_sample_mse.dtype, device = per_sample_mse.device)

    try:
        print(f"To check wi: {wi.shape}")
    except:
        raise ValueError("Wrong Type.")

    L = torch.sum(wi*per_sample_mse) / per_sample_mse.shape[0]
    print(f"To check L: {L}")

    return {"snr": snr, "weights": wi, "loss": float(L)}
