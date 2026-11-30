
from datasets import load_dataset
import pandas as pd


def load_ag_news():

    # Load dataset from Hugging Face
    dataset = load_dataset("fancyzhx/ag_news")

    # Convert to DataFrames
    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    return train_df, test_df


if __name__ == "__main__":

    train_df, test_df = load_ag_news()

    print("TRAIN DATA")
    print(train_df.head())

    print("\nTEST DATA")
    print(test_df.head())

    print("\nTrain shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    print("\nColumns:", train_df.columns.tolist())

    print("\nMissing values:")
    print(train_df.isnull().sum())
