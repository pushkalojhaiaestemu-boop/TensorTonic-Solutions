import numpy as np

def swish(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    # pass
    x = np.array(x)
    swish_x = [x_e/(1 + np.e**(-x_e)) for x_e in x]
    return np.array(swish_x)