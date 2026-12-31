import numpy as np
from dataset import load_metadata, PROJECT_DIR
from features import extract_melspec

OUT_FILE = PROJECT_DIR / "data" / "melspecs.npz"

clips = load_metadata()

print("Computing mel spectrograms for 400 clips...")
X = np.array([extract_melspec(c["path"]) for c in clips])   # shape (400, 128, 216)
y = np.array([c["label"] for c in clips])                  # shape (400,)
folds = np.array([c["fold"] for c in clips])               # shape (400,)

np.savez(OUT_FILE, X=X, y=y, folds=folds)
print("Spectrograms shape:", X.shape)
print("Saved to", OUT_FILE)