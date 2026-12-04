from pathlib import Path

# Dossiers du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Catégories AG News
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
LABEL2ID = {name: number for number, name in enumerate(LABELS)}
ID2LABEL = {number: name for name, number in LABEL2ID.items()}

# Réglages du modèle RNN
SEED = 42
VOCAB_SIZE = 30000
MAX_LEN = 128
EMBEDDING_DIM = 100
RNN_UNITS = 64
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001

MODEL_PATH = ARTIFACTS_DIR / "rnn_ag_news.keras"
VOCAB_PATH = ARTIFACTS_DIR / "vocabulary.json"
FINAL_MODEL_PATH = ARTIFACTS_DIR / "best_sequence_model.keras"
GLOVE_PATH = DATA_DIR / "glove" / "glove.6B.100d.txt"
