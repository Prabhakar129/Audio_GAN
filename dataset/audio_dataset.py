import os
import torch
import librosa
import numpy as np
from torch.utils.data import Dataset

class AudioDataset(Dataset):
    def __init__(self, folder, sample_rate=16000, duration=2, n_mels=64, cache_dir="data/processed"):
        self.files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".wav")]
        self.sample_rate = sample_rate
        self.samples = sample_rate * duration
        self.n_mels = n_mels
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.files)

    def load_audio(self, path):
        # Use cached mel if exists
        filename = os.path.basename(path).replace(".wav", ".pt")
        cached_path = os.path.join(self.cache_dir, filename)
        if os.path.exists(cached_path):
            return torch.load(cached_path)

        # Load wav
        wav, sr = librosa.load(path, sr=self.sample_rate, mono=True)
        if len(wav) < self.samples:
            wav = np.pad(wav, (0, self.samples - len(wav)))
        else:
            wav = wav[:self.samples]

        # Convert to mel spectrogram
        mel = librosa.feature.melspectrogram(y=wav, sr=self.sample_rate, n_mels=self.n_mels)
        mel = librosa.power_to_db(mel, ref=np.max)
        mel = (mel + 80) / 80  # normalize [0,1]
        mel_tensor = torch.tensor(mel).unsqueeze(0).float()

        # Save cache
        torch.save(mel_tensor, cached_path)
        return mel_tensor

    def __getitem__(self, idx):
        return self.load_audio(self.files[idx])