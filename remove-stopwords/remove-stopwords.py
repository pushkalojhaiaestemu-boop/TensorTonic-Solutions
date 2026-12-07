def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    # Write code here
    # pass
    toks_non_stop = []
    for tok in tokens:
        if tok in stopwords:
            continue
        else:
            toks_non_stop.append(tok)

    return toks_non_stop