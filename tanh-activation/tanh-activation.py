import numpy as np

def tanh(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    # pass
    x = np.array(x)
    print(f"to check {x.shape}")
    tanh_x = np.array([(np.e**x_e - np.e**(-x_e)) / (np.e**x_e + np.e**(-x_e)) for x_e in x])
    return tanh_x