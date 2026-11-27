import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    # pass
    x = np.array(x)

    f_x = np.array([x_e if x_e >= 0 else alpha*x_e for x_e in x])

    return f_x
    