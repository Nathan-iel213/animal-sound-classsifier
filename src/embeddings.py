import numpy as np
import torch
import librosa
from transformers import ASTFeatureExtractor, ASTModel
from dataset import load_metadata, PROJECT_DIR

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000  # AST was trained on 16 kHz audio, so we must match it
OUT_FILE = PROJECT_DIR / "data" / "ast_embeddings.npz"

print("Loading pretrained model (downloads ~350 MB the first time)...")
extractor = ASTFeatureExtractor.from_pretrained(MODEL_NAME)
model = ASTModel.from_pretrained(MODEL_NAME)
model.eval()

clips = load_metadata()
embeddings = []

with torch.no_grad():
    for i, clip in enumerate(clips, start=1):
        audio, _ = librosa.load(clip["path"], sr=SR)
        inputs = extractor(audio, sampling_rate=SR, return_tensors="pt")
        outputs = model(**inputs)
        embeddings.append(outputs.pooler_output[0].numpy())   # 768 numbers
        if i % 50 == 0:
            print(f"  {i}/{len(clips)} clips done")

X = np.array(embeddings)                         # shape (400, 768)
y = np.array([c["label"] for c in clips])
folds = np.array([c["fold"] for c in clips])

np.savez(OUT_FILE, X=X, y=y, folds=folds)
print("Embeddings shape:", X.shape)
print("Saved to", OUT_FILE)