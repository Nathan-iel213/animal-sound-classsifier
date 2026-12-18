import librosa
from dataset import load_metadata

clips = load_metadata()


# Pick the First Dog Clip
dog = [c for c in clips if c ["category"] == "dog"][0]
print("File:", dog["path"])

y, sr = librosa.load(dog["path"], sr = 22050)

print("Sample rate:", sr)
print("Number of samples:", len(y))
print("Duration (seconds):", len(y) / sr)
print("First 10 samples:", y[:10])
print("Loudest value:", y.max())