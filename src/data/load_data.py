import pandas as pd
from datasets import load_dataset


def load_data():
    """Télécharge AG News et renvoie les tableaux train et test."""
    dataset = load_dataset("fancyzhx/ag_news")
    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])
    return train_df, test_df
