import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm

from dataset.audio_dataset import AudioDataset
from models.generator import Generator
from models.discriminator import Discriminator
from training.losses import gradient_penalty
from training.utils import weights_init
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# Hyperparameters
z_dim = 100
lr = 1e-4
batch_size = 32
critic_iterations = 5
lambda_gp = 10
epochs = 50

# Dataset
dataset = AudioDataset("data/raw_wav")
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Models
G = Generator(z_dim).to(device)
D = Discriminator().to(device)
G.apply(weights_init)
D.apply(weights_init)

# Optimizers
opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))

# Create checkpoints folder
os.makedirs("checkpoints", exist_ok=True)

# Training loop
for epoch in range(epochs):
    for real in tqdm(loader):
        real = real.to(device)
        if real.dim() == 3:
            real = real.unsqueeze(1)  # (B, 1, H, W)

        # Train Critic
        for _ in range(critic_iterations):
            z = torch.randn(real.size(0), z_dim, 1, 1).to(device)
            fake = G(z)

            D_real = D(real)
            D_fake = D(fake.detach())

            gp = gradient_penalty(D, real, fake, device)
            loss_D = -(torch.mean(D_real) - torch.mean(D_fake)) + lambda_gp * gp

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

        # Train Generator
        z = torch.randn(real.size(0), z_dim, 1, 1).to(device)
        fake = G(z)
        loss_G = -torch.mean(D(fake))

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    # Save checkpoints
    torch.save(G.state_dict(), f"checkpoints/generator_epoch_{epoch+1}.pth")
    torch.save(D.state_dict(), f"checkpoints/discriminator_epoch_{epoch+1}.pth")

    print(f"Epoch {epoch+1} | D Loss: {loss_D:.4f} | G Loss: {loss_G:.4f}")