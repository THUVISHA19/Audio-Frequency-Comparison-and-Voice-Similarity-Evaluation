import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load Audio Files
# -----------------------------
audio_path_1 = "audio1.wav"
audio_path_2 = "audio2.wav"

# Load audio (mono & same sample rate)
signal1, sr1 = librosa.load(audio_path_1, sr=None, mono=True)
signal2, sr2 = librosa.load(audio_path_2, sr=None, mono=True)

# Make sampling rates equal
sr = min(sr1, sr2)

signal1 = librosa.resample(signal1, orig_sr=sr1, target_sr=sr)
signal2 = librosa.resample(signal2, orig_sr=sr2, target_sr=sr)

# Trim signals to same length
min_len = min(len(signal1), len(signal2))
signal1 = signal1[:min_len]
signal2 = signal2[:min_len]

# -----------------------------
# Frequency Domain (FFT)
# -----------------------------
fft1 = np.abs(np.fft.fft(signal1))
fft2 = np.abs(np.fft.fft(signal2))

freqs = np.fft.fftfreq(len(fft1), 1/sr)

# Use only positive frequencies
half = len(freqs) // 2
freqs = freqs[:half]
fft1 = fft1[:half]
fft2 = fft2[:half]

# -----------------------------
# Similarity Calculation
# -----------------------------
fft1_norm = fft1 / np.linalg.norm(fft1)
fft2_norm = fft2 / np.linalg.norm(fft2)

similarity_score = cosine_similarity(
    fft1_norm.reshape(1, -1),
    fft2_norm.reshape(1, -1)
)[0][0]

# -----------------------------
# Plot Frequency Domain Graph
# -----------------------------
plt.figure(figsize=(12, 6))
plt.plot(freqs, fft1, label="Audio 1", alpha=0.7)
plt.plot(freqs, fft2, label="Audio 2", alpha=0.7)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Domain Comparison of Two Audio Signals")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Output Result
# -----------------------------
print("Similarity Score (Cosine Similarity):", round(similarity_score, 4))
