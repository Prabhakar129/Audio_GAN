import os
import torch
import librosa
import numpy as np

def preprocess_wav(file_path, sample_rate=16000, duration=2, n_mels=64):
    """
    Load a WAV file and convert it into a normalized mel-spectrogram tensor.
    """
    samples = sample_rate * duration

    # Load audio
    wav, sr = librosa.load(file_path, sr=sample_rate, mono=True)

    # Pad or truncate
    if len(wav) < samples:
        wav = np.pad(wav, (0, samples - len(wav)))
    else:
        wav = wav[:samples]

    # Mel spectrogram
    mel = librosa.feature.melspectrogram(y=wav, sr=sample_rate, n_mels=n_mels)
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel + 80) / 80  # normalize to [0,1]

    # Convert to tensor (1, n_mels, time)
    return torch.tensor(mel).unsqueeze(0).float()


def preprocess_folder(folder_path, cache_dir="data/processed", sample_rate=16000, duration=2, n_mels=64):
    """
    Preprocess all WAV files in a folder and save cached tensors.
    """
    os.makedirs(cache_dir, exist_ok=True)
    for file in os.listdir(folder_path):
        if not file.endswith(".wav"):
            continue
        file_path = os.path.join(folder_path, file)
        cached_file = os.path.join(cache_dir, file.replace(".wav", ".pt"))
        if not os.path.exists(cached_file):
            mel_tensor = preprocess_wav(file_path, sample_rate, duration, n_mels)
            torch.save(mel_tensor, cached_file)
            print(f"Saved: {cached_file}")