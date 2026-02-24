import librosa

def mel_to_audio(mel, sr=16000, n_fft=1024, hop_length=256):
    mel = mel.squeeze().cpu().numpy()
    mel = mel * 80 - 80
    mel = librosa.db_to_power(mel)
    audio = librosa.feature.inverse.mel_to_audio(
        M=mel,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length
    )
    return audio