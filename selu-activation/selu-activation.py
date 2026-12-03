import math

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    # Write code here
    # pass

    x = np.array(x)
    lamb, alpha = 1.0507, 1.6733
    selu_x = [ lamb*x_e if x_e > 0 else lamb*alpha*(np.e**x_e - 1) for x_e in x]
    return selu_x