from collections import Counter


def build_vocabulary(texts, max_words=30000):
    """Crée un dictionnaire mot -> numéro. 0 = padding, 1 = mot inconnu."""
    counts = Counter(word.lower() for text in texts for word in text.split())
    vocabulary = {"<PAD>": 0, "<OOV>": 1}
    for word, _ in counts.most_common(max_words - 2):
        vocabulary[word] = len(vocabulary)
    return vocabulary


def texts_to_sequences(texts, vocabulary):
    """Remplace chaque mot par son numéro."""
    sequences = []
    for text in texts:
        sequence = [vocabulary.get(word.lower(), 1) for word in text.split()]
        sequences.append(sequence)
    return sequences


def pad_sequences(sequences, max_length=128):
    """Coupe les textes trop longs et ajoute des zéros aux textes courts."""
    result = []
    for sequence in sequences:
        sequence = sequence[:max_length]
        sequence += [0] * (max_length - len(sequence))
        result.append(sequence)
    return result
