import sys
import numpy as np
import torch
import librosa
from transformers import ASTFeatureExtractor, ASTModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from dataset import ANIMALS, PROJECT_DIR

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000


def embed(path, extractor, model):
    """Turn one audio file into a 768-number AST embedding."""
    audio, _ = librosa.load(path, sr=SR)
    inputs = extractor(audio, sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():
        return model(**inputs).pooler_output[0].numpy()


# 1. Read the audio file path from the command line
if len(sys.argv) != 2:
    print("Usage: python predict.py path/to/audio_file")
    sys.exit(1)
audio_path = sys.argv[1]

# 2. Train the final classifier on ALL 400 clips
data = np.load(PROJECT_DIR / "data" / "ast_embeddings.npz")
classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
classifier.fit(data["X"], data["y"])

# 3. Load the pretrained AST model (already downloaded, so this is quick)
extractor = ASTFeatureExtractor.from_pretrained(MODEL_NAME)
ast = ASTModel.from_pretrained(MODEL_NAME)
ast.eval()

# 4. Embed the new file and predict
emb = embed(audio_path, extractor, ast)
probs = classifier.predict_proba([emb])[0]   # 10 probabilities, adding up to 1

print(f"\nPredictions for {audio_path}:")
for i in np.argsort(probs)[::-1][:3]:        # top 3, highest first
    print(f"  {ANIMALS[i]:8s} {probs[i]:.1%}")