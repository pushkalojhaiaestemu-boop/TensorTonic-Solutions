import math
import numpy as np

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    # Write code here
    # pass

    elu_x = [x_e if x_e > 0 else alpha*(math.e**x_e - 1) for x_e in x]

    return elu_x