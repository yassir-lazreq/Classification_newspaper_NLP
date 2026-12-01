import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from src.preprocessing import clean_text
from src.config import DATA_DIR, SEED, VALIDATION_SPLIT

class DataLoader:
    def __init__(self):
        self.train_path = DATA_DIR / "train_clean.parquet"
        self.test_path = DATA_DIR / "test_clean.parquet"

    def process_and_save(self):
        """Loads raw AG News, cleans it, and saves to disk."""
        print("Loading raw dataset from HuggingFace...")
        dataset = load_dataset("fancyzhx/ag_news")
        
        train_df = dataset["train"].to_pandas()
        test_df = dataset["test"].to_pandas()
        
        print("Cleaning text...")
        train_df['clean_text'] = train_df['text'].apply(clean_text)
        test_df['clean_text'] = test_df['text'].apply(clean_text)
        
        # Keep only what we need
        train_df = train_df[['clean_text', 'label']]
        test_df = test_df[['clean_text', 'label']]
        
        # Save to disk
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(self.train_path)
        test_df.to_parquet(self.test_path)
        print(f"Saved to {self.train_path} and {self.test_path}")

    def load_processed(self):
        """Loads the cleaned Parquet files."""
        if not self.train_path.exists():
            raise FileNotFoundError("Data not found. Run process_and_save() first.")
        
        train_df = pd.read_parquet(self.train_path)
        test_df = pd.read_parquet(self.test_path)
        
        return train_df, test_df

    def get_train_val_test_split(self):
        """Loads data and returns train, validation, and test splits."""
        train_df, test_df = self.load_processed()
        
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_df['clean_text'].values, 
            train_df['label'].values, 
            test_size=VALIDATION_SPLIT, 
            random_state=SEED, 
            stratify=train_df['label'].values
        )
        
        test_texts = test_df['clean_text'].values
        test_labels = test_df['label'].values
        
        return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)