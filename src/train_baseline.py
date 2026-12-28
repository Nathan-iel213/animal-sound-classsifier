import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from dataset import load_metadata, ANIMALS
from features import extract_mfcc
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from dataset import PROJECT_DIR

TEST_FOLD = 5  # clips in this fold are kept aside for testing

clips = load_metadata()

# Turn every clip into 40 numbers (this takes a minute)
print("Extracting features from 400 clips...")
X = np.array([extract_mfcc(c["path"]) for c in clips])   # shape (400, 40)
y = np.array([c["label"] for c in clips])                # shape (400,)
folds = np.array([c["fold"] for c in clips])             # shape (400,)

# Split into training and testing by fold
train = folds != TEST_FOLD
test = folds == TEST_FOLD

X_train, y_train = X[train], y[train]
X_test, y_test = X[test], y[test]
print(f"Training clips: {len(X_train)}, test clips: {len(X_test)}")

# Create and train the model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Test it on clips it has never seen
predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)

print(f"Accuracy on fold {TEST_FOLD}: {acc:.1%}")
print(f"Random guessing would get about: {1 / len(ANIMALS):.0%}")


# Draw the confusion matrix and save it
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay.from_predictions(
    y_test, predictions,
    display_labels=ANIMALS,
    xticks_rotation=45,
    colorbar=False,
    ax=ax,
)
ax.set_title(f"Baseline (Random Forest on MFCCs), fold {TEST_FOLD}: {acc:.1%}")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "results" / "baseline_confusion_matrix.png")
print("Saved confusion matrix to results/baseline_confusion_matrix.png")