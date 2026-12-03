import numpy as np
import pandas as pd
from datasets import DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, SEED, VALIDATION_SPLIT
from src.preprocessing import clean_text


class AGNewsDataLoader:
    def __init__(self):
        self.train_path = DATA_DIR / "train_clean.parquet"
        self.test_path = DATA_DIR / "test_clean.parquet"

    def load_raw(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load the original AG News train and test splits."""
        dataset = load_dataset("fancyzhx/ag_news", streaming=False)
        if not isinstance(dataset, DatasetDict):
            raise TypeError(
                "Expected the AG News dataset to contain train and test splits."
            )
        train_df = pd.DataFrame(dataset["train"][:])
        test_df = pd.DataFrame(dataset["test"][:])
        return train_df, test_df

    def process_and_save(self) -> None:
        """Clean the raw dataset and save the text and labels to Parquet."""
        print("Loading raw dataset from Hugging Face...")
        train_df, test_df = self.load_raw()

        print("Cleaning text...")
        train_df["clean_text"] = train_df["text"].apply(clean_text)
        test_df["clean_text"] = test_df["text"].apply(clean_text)

        train_df = train_df[["clean_text", "label"]]
        test_df = test_df[["clean_text", "label"]]

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(self.train_path)
        test_df.to_parquet(self.test_path)
        print(f"Saved to {self.train_path} and {self.test_path}")

    def load_processed(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load the cleaned Parquet train and test splits."""
        if not self.train_path.exists() or not self.test_path.exists():
            raise FileNotFoundError(
                "Processed data not found. Run process_and_save() first."
            )

        train_df = pd.read_parquet(self.train_path)
        test_df = pd.read_parquet(self.test_path)
        expected_columns = {"clean_text", "label"}
        for split_name, dataframe in (("train", train_df), ("test", test_df)):
            if not expected_columns.issubset(dataframe.columns):
                raise ValueError(
                    f"Processed {split_name} data must contain "
                    f"{sorted(expected_columns)} columns."
                )
        return train_df, test_df

    def get_train_val_test_split(
        self,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        """Return seeded, stratified train, validation, and test arrays."""
        train_df, test_df = self.load_processed()

        train_labels_all = train_df["label"].to_numpy()
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_df["clean_text"].to_numpy(),
            train_labels_all,
            test_size=VALIDATION_SPLIT,
            random_state=SEED,
            stratify=train_labels_all,
        )

        test_texts = test_df["clean_text"].to_numpy()
        test_labels = test_df["label"].to_numpy()
        return (
            (train_texts, train_labels),
            (val_texts, val_labels),
            (test_texts, test_labels),
        )
