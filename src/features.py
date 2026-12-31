import librosa
import numpy as np

SR = 22050  # sample rate used for every clip


def extract_mfcc(path, n_mfcc=20):
    """Load a clip and summarise it as a fixed list of 40 numbers."""
    y, sr = librosa.load(path, sr=SR)

    # 20 MFCC values for every time step -> shape (20, ~216)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    # Average and spread of each MFCC over time -> 20 + 20 = 40 numbers
    means = mfcc.mean(axis=1)
    stds = mfcc.std(axis=1)
    return np.concatenate([means, stds])


if __name__ == "__main__":
    from dataset import load_metadata

    clip = load_metadata()[0]
    feats = extract_mfcc(clip["path"])
    print("Clip:", clip["category"])
    print("Feature vector shape:", feats.shape)
    print("First 5 numbers:", feats[:5])


def extract_melspec(path, n_mels=128):
    """Load a clip and return its mel spectrogram in decibels, shape (128, 216)."""
    y, sr = librosa.load(path, sr=SR)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max)