import numpy as np

def relu(x) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    # pass
    
    
    if isinstance(x, int):
        return np.array(max(0, x))
    else:
        x = np.array(x)

    if len(x.shape) == 1:    
        relu_x = [max(0, x_e) for x_e in x]
    elif len(x.shape) == 2:
        relu_x = []
        for i in range(x.shape[0]):
            relu_temp = [max(0, x_e) for x_e in x[i]]
            relu_x.append(np.array(relu_temp))

    else:
        relu_x = []
        for i in range(x.shape[0]):
            relu_temp = []
            for j in range(x.shape[1]):
                relu_tt = [max(0, x_e) for x_e in x[i][j]]
                relu_temp.append(np.array(relu_tt))

            relu_x.append(np.array(relu_temp))

    return np.array(relu_x)