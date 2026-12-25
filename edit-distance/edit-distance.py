import torch
import numpy as np

def edit_distance(s1: str, s2: str) -> int:
    """
    Returns the minimum number of edits between the strings.
    """
    # Write code here
    # pass
    # create m+1Xn+1 DP table

    dp_col, dp_row = torch.arange(len(s1) + 1), torch.arange(len(s2) + 1)

    dp = dp_col[:, None] + dp_row[None, :]

    for i in range(1, len(s1)+1):
        for j in range(1, len(s2)+1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    return int(dp[len(s1)][len(s2)])
            
    