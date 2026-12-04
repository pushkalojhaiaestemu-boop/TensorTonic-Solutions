import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    # pass

    # figure out the 
    if isinstance(x, int):
        return (x/2)*(1 + math.erf(x/math.sqrt(2)))

    x = np.array(x)
    if len(x.shape) == 1:
        gelu_x = np.array([(x_e/2)*(1 + math.erf(x_e/math.sqrt(2))) for x_e in x])
    elif (len(x.shape)) == 2:
        gelu_x = []
        for i in range(x.shape[0]):
            gelu_temp = np.array([(x_e/2)*(1 + math.erf(x_e/math.sqrt(2))) for x_e in x[i]])
            gelu_x.append(gelu_temp)
        gelu_x = np.array(gelu_x)
    else:
        gelu_x = []
        for i in range(x.shape[0]):
            gelu_temp = []
            for j in range(x.shape[1]):
                gelu_temp_temp = np.array([(x_e/2)*(1 + math.erf(x_e/math.sqrt(2))) for x_e in x[i][j]])
                gelu_temp.append(gelu_temp_temp)

            gelu_x.append(np.array(gelu_temp))
        gelu_x = np.array(gelu_x)
    return gelu_x