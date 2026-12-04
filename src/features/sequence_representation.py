"""Small helpers to turn text into padded integer sequences."""

from collections import Counter

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"


def build_vocabulary(texts: list[str], max_words: int = 30000) -> dict[str, int]:
    """Build a word-to-index dictionary. Index 0 is reserved for padding."""
    counts = Counter(word for text in texts for word in str(text).lower().split())
    vocabulary = {PAD_TOKEN: 0, OOV_TOKEN: 1}
    for word, _ in counts.most_common(max_words - len(vocabulary)):
        vocabulary[word] = len(vocabulary)
    return vocabulary


def texts_to_sequences(texts: list[str], vocabulary: dict[str, int]) -> list[list[int]]:
    """Replace each word with its index; unknown words receive index 1."""
    unknown_index = vocabulary[OOV_TOKEN]
    return [
        [vocabulary.get(word.lower(), unknown_index) for word in str(text).split()]
        for text in texts
    ]


def pad_sequences(
    sequences: list[list[int]], max_length: int = 128, padding: str = "post", truncating: str = "post"
) -> list[list[int]]:
    """Make all sequences the same length using 0 for padding.

    padding/truncating can be ``post`` (right/end) or ``pre`` (left/start).
    """
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    if padding not in {"pre", "post"} or truncating not in {"pre", "post"}:
        raise ValueError("padding and truncating must be 'pre' or 'post'")

    result = []
    for sequence in sequences:
        sequence = list(sequence)
        if len(sequence) > max_length:
            sequence = sequence[-max_length:] if truncating == "pre" else sequence[:max_length]
        missing = max_length - len(sequence)
        zeros = [0] * missing
        result.append(zeros + sequence if padding == "pre" else sequence + zeros)
    return result
