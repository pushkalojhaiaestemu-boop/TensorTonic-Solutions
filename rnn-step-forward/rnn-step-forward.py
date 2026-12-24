import numpy as np

def rnn_step_forward(x_t: list, h_prev: list, Wx: list, Wh: list, b: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (H,).
    """
    # Write code here
    # pass

    x_t, Wx, h_prev, Wh, b = np.array(x_t), np.array(Wx), np.array(h_prev), np.array(Wh), np.array(b) 

    a_t = x_t.T @ Wx + h_prev.T @ Wh + b
    h_t = np.tanh(a_t)
    return h_t
    