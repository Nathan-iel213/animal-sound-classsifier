import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from dataset import PROJECT_DIR
from model import AnimalCNN

TEST_FOLD = 5
EPOCHS = 60
BATCH_SIZE = 16
LEARNING_RATE = 0.001

torch.manual_seed(42)  # same random start every run, so results are repeatable


def augment(xb):
    """Randomly shift and mask each spectrogram in a batch."""
    xb = xb.clone()   # work on a copy, don't change the original data
    for i in range(len(xb)):
        # 1. Time shift: slide left/right by up to 50 time steps
        shift = torch.randint(-50, 51, (1,)).item()
        xb[i] = torch.roll(xb[i], shifts=shift, dims=2)

        # 2. Frequency mask: hide a random band of up to 15 rows
        f = torch.randint(0, 16, (1,)).item()
        f0 = torch.randint(0, 128 - f, (1,)).item()
        xb[i, :, f0:f0 + f, :] = 0

        # 3. Time mask: hide a random stretch of up to 29 columns
        t = torch.randint(0, 30, (1,)).item()
        t0 = torch.randint(0, 216 - t, (1,)).item()
        xb[i, :, :, t0:t0 + t] = 0
    return xb


# 1. Load the cached spectrograms
data = np.load(PROJECT_DIR / "data" / "melspecs.npz")
X, y, folds = data["X"], data["y"], data["folds"]

# 2. Split by fold (same as the baseline)
train = folds != TEST_FOLD
test = folds == TEST_FOLD
X_train, y_train = X[train], y[train]
X_test, y_test = X[test], y[test]

# 3. Normalise using the TRAINING data only
mean, std = X_train.mean(), X_train.std()
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# 4. Convert to PyTorch tensors and add the channel dimension
X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)  # (320, 1, 128, 216)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)    # (80, 1, 128, 216)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train),
                          batch_size=BATCH_SIZE, shuffle=True)

# 5. Model, loss function and optimiser
model = AnimalCNN()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 6. Training loop
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:          # one batch of 16 clips at a time
        xb = augment(xb)                 # random variation each time
        optimizer.zero_grad()            # clear the previous batch's nudges
        scores = model(xb)               # forward pass: predictions
        loss = loss_fn(scores, yb)       # how wrong were they?
        loss.backward()                  # backpropagation: work out the nudges
        optimizer.step()                 # apply the nudges to the weights
        total_loss += loss.item() * len(xb)
    avg_loss = total_loss / len(X_train)

    # Check accuracy on the unseen test clips
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test).argmax(dim=1)
        test_acc = (test_preds == y_test).float().mean().item()

    print(f"Epoch {epoch:2d} | train loss {avg_loss:.3f} | test accuracy {test_acc:.1%}")

# 7. Save the trained weights
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
torch.save(model.state_dict(), MODELS_DIR / "cnn.pt")
print(f"\nFinal test accuracy: {test_acc:.1%}  (baseline was 61.3%)")