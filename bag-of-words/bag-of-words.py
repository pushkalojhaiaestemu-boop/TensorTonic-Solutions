import numpy as np
from collections import Counter

def bag_of_words_vector(tokens: list, vocab: list) -> np.ndarray:
    """
    Returns a NumPy array with length len(vocab).
    """
    # Write code here
    # pass
    count_freq = Counter(tokens)
    # vocab_d = {key: 0 for key in vocab}
    # for key in vocab:
    #     if key in count_freq:
    #         vocab_d[key] = count_freq[key]
    #     else:
    #         continue


    # ans = []
    # for key in vocab_d:
    #     ans.append(vocab_d[key])

    return np.array([count_freq[word] for word in vocab], dtype = int)



    
    