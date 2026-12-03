
def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """

    # Convert each string into UTF-8 byte token IDs
    sequences = [
        list(text.encode("utf-8"))
        for text in corpus
    ]

    # Initial vocabulary: IDs 0-255 represent individual bytes
    token_bytes = {i: bytes([i]) for i in range(256)}

    vocab = []
    merges = []

    next_id = 256

    while next_id < vocab_size:

        # Count adjacent pairs within each sequence
        pair_counts = {}

        for seq in sequences:
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        # Stop if no adjacent pairs remain
        if not pair_counts:
            break

        # Select most frequent pair.
        # Ties: lexicographically greater concatenation components,
        # comparing left bytes first, then right bytes.
        best_pair = max(
            pair_counts,
            key=lambda p: (
                pair_counts[p],
                token_bytes[p[0]],
                token_bytes[p[1]]
            )
        )

        left, right = best_pair

        # Create new token by concatenating byte strings
        new_bytes = token_bytes[left] + token_bytes[right]

        # Assign new token ID
        new_id = next_id
        token_bytes[new_id] = new_bytes

        vocab.append([new_id, list(new_bytes)])
        merges.append([left, right, new_id])

        # Replace matching pairs left-to-right without overlap
        for seq_idx, seq in enumerate(sequences):
            new_seq = []
            i = 0

            while i < len(seq):
                if (
                    i < len(seq) - 1
                    and seq[i] == left
                    and seq[i + 1] == right
                ):
                    new_seq.append(new_id)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1

            sequences[seq_idx] = new_seq

        next_id += 1

    return {
        "vocab": vocab,
        "merges": merges
    }
