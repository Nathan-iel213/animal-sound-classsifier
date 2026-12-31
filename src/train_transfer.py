import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from dataset import ANIMALS, PROJECT_DIR

# Load the cached AST embeddings
data = np.load(PROJECT_DIR / "data" / "ast_embeddings.npz")
X, y, folds = data["X"], data["y"], data["folds"]   # X shape (400, 768)
# SANITY CHECK: shuffle the labels so they're meaningless
y = np.random.default_rng(0).permutation(y)

all_true, all_pred = [], []
fold_scores = []

# 5-fold cross-validation: each fold is the test set once
for test_fold in range(1, 6):
    train = folds != test_fold
    test = folds == test_fold

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X[train], y[train])
    preds = model.predict(X[test])

    acc = accuracy_score(y[test], preds)
    fold_scores.append(acc)
    all_true.extend(y[test])
    all_pred.extend(preds)
    print(f"Fold {test_fold}: {acc:.1%}")

print(f"\nMean accuracy over 5 folds: {np.mean(fold_scores):.1%} "
      f"(± {np.std(fold_scores):.1%})")
print(f"Fold 5 only, to compare with baseline (61.3%) and CNN (~57%): "
      f"{fold_scores[4]:.1%}")

# Confusion matrix over all 400 test predictions
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay.from_predictions(
    all_true, all_pred,
    display_labels=ANIMALS,
    xticks_rotation=45,
    colorbar=False,
    ax=ax,
)
ax.set_title(f"Transfer learning (AST + logistic regression), "
             f"5-fold: {np.mean(fold_scores):.1%}")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "results" / "transfer_confusion_matrix.png")
print("Saved confusion matrix to results/transfer_confusion_matrix.png")