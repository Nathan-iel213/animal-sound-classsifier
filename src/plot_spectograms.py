import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from dataset import load_metadata, PROJECT_DIR


# Folder for saved plots
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

clips = load_metadata()
dog = [c for c in clips if c["category"] == "dog"][0]
rooster = [c for c in clips if c["category"] == "rooster"][0]

# A 2x2 grid of plots: top row = waveforms, bottom row = spectrograms
fig, axes = plt.subplots(2, 2, figsize=(12, 6))

for col, clip in enumerate([dog, rooster]):
    y, sr = librosa.load(clip["path"], sr=22050)

    # Top row: waveform
    librosa.display.waveshow(y, sr=sr, ax=axes[0, col])
    axes[0, col].set_title(f"{clip['category']} - waveform")

    # Bottom row: mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel",
                             ax=axes[1, col])
    axes[1, col].set_title(f"{clip['category']} - mel spectrogram")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "dog_vs_rooster.png")
print("Saved to", RESULTS_DIR / "dog_vs_rooster.png")