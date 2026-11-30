from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
NUM_CLASSES = len(LABELS)
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

MAX_LEN = 128            
VOCAB_SIZE = 30_000      
OOV_TOKEN = "<OOV>"

EMBEDDING_DIM = 100      
GLOVE_PATH = DATA_DIR / "glove" / "glove.6B.100d.txt"

BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.10  
EARLY_STOPPING_PATIENCE = 3
DROPOUT = 0.3
RNN_UNITS = 64