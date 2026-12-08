
from collections import Counter
def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    # Write code here
    # pass
    count = Counter()
    for i in range(len(sentences)):
        count_temp = Counter(sentences[i])
        # print(count_temp)
        count = count + count_temp

    return dict(count)
        