import torch
import os
import soundfile as sf
from models.generator import Generator
from inference.mel_to_audio import mel_to_audio

device = "cuda" if torch.cuda.is_available() else "cpu"

# Settings
z_dim = 100
num_samples = 50
checkpoint_path = "checkpoints/generator_epoch_50.pth"  # adjust if last epoch is different
output_folder = "data/generated"
os.makedirs(output_folder, exist_ok=True)

# Load Generator
G = Generator(z_dim=z_dim).to(device)
G.load_state_dict(torch.load(checkpoint_path))
G.eval()

with torch.no_grad():
    for i in range(num_samples):
        z = torch.randn(1, z_dim, 1, 1).to(device)
        fake_mel = G(z)
        audio = mel_to_audio(fake_mel, target_duration=4.0)
        output_path = os.path.join(output_folder, f"generated_{i}.wav")
        sf.write(output_path, audio, 16000)

print("Generation complete!")