import librosa
import numpy as np

def mel_to_audio(mel, sr=16000, n_fft=1024, hop_length=256, target_duration=4.0):
    mel = mel.squeeze().cpu().numpy()
    mel = mel * 80 - 80
    mel = librosa.db_to_power(mel)
    audio = librosa.feature.inverse.mel_to_audio(
        M=mel,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length
    )
    
    # Calculate current duration and stretch to target duration
    current_duration = len(audio) / sr
    if current_duration < target_duration:
        stretch_factor = target_duration / current_duration
        audio = librosa.effects.time_stretch(audio, rate=stretch_factor)
    
    # Ensure exact target duration
    target_length = int(target_duration * sr)
    if len(audio) > target_length:
        audio = audio[:target_length]
    else:
        audio = np.pad(audio, (0, target_length - len(audio)))
    
    return audio
