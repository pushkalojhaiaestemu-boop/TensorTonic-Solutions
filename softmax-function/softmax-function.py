import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    # pass
    x = np.array(x)
    if len(x.shape) ==  2:
        pi_full = []
        for i in range(x.shape[0]):
            max_xe = max(x[i])
            pi = [np.e**(x_e - max_xe) for x_e in x[i]]
            pi_sum = np.sum(pi)
            pi = [pi_e / pi_sum for pi_e in pi]
            pi_full.append(np.array(pi))

        pi_full = np.array(pi_full)
    elif len(x.shape) == 1:
        max_xe = max(x)
        pi = [np.e**(x_e - max_xe) for x_e in x]
        pi_sum = np.sum(pi)
        pi = [pi_e / pi_sum for pi_e in pi]
        pi_full = np.array(pi)

    return pi_full
            