import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from dataset import get_medical_image_dataloader
from model import Generator, Discriminator
from utils import save_generated_images

# Hyperparameters
batch_size = 32
image_size = 64
num_epochs = 50  # Set to 50 for full training
lr = 0.0001
beta1 = 0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset path - update this to your dataset directory
data_dir = "../medical_images"

# Create dataloader
dataloader = get_medical_image_dataloader(data_dir, image_size, batch_size, num_workers=0, grayscale=False, use_flat=False)

# Dataset sanity checks and visualization
print("Performing dataset sanity checks...")
try:
    # Get a batch of real images
    imgs, _ = next(iter(dataloader))
    print(f"Dataset loaded successfully!")
    print(f"Image batch shape: {imgs.shape}")
    print(f"Image value range: [{imgs.min().item():.4f}, {imgs.max().item():.4f}]")
    print(f"Expected shape: (batch_size={batch_size}, channels=3, height={image_size}, width={image_size})")

    # Verify shape and value range
    expected_shape = (batch_size, 3, image_size, image_size)
    if imgs.shape != expected_shape:
        print(f"⚠️  WARNING: Shape mismatch! Got {imgs.shape}, expected {expected_shape}")
    else:
        print("✅ Shape verification passed!")

    # Check value range (should be in [-1, 1] due to Tanh normalization)
    if not (-1.1 <= imgs.min().item() <= -0.9 and 0.9 <= imgs.max().item() <= 1.1):
        print(f"⚠️  WARNING: Value range might be incorrect for Tanh normalization!")
        print("   Expected range: approximately [-1, 1]")
    else:
        print("✅ Value range verification passed!")

    # Save debug visualization of real images
    debug_path = "debug_real_batch.png"
    vutils.save_image(imgs[:16], debug_path, nrow=4, normalize=True, value_range=(-1, 1))
    print(f"✅ Saved debug visualization to: {debug_path}")
    print("   Check this image to verify your medical images look correct!")

except Exception as e:
    print(f"❌ ERROR: Failed to load dataset: {e}")
    print("   Please check your dataset path and ensure images exist.")
    exit(1)

print("-" * 60)

# Create models
netG = Generator(latent_dim=100, channels=3).to(device)
netD = Discriminator(channels=3).to(device)

# Apply weight initialization
from model import init_weights
netG.apply(init_weights)
netD.apply(init_weights)

# Loss function (BCEWithLogitsLoss for numerical stability)
criterion = nn.BCEWithLogitsLoss()

# Optimizers
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

# Fixed noise for generating images
fixed_noise = torch.randn(64, 100, 1, 1, device=device)

import time
import psutil
import torch.multiprocessing as mp

def main():
    print("Starting Training Loop...")

    for epoch in range(num_epochs):
        start_time = time.time()
        for i, data in enumerate(dataloader, 0):
            ############################
            # (1) Update D network
            ###########################
            netD.zero_grad()
            real_images = data[0].to(device)  # Expecting RGB images
            b_size = real_images.size(0)
            label_real = torch.full((b_size, 1), 1., dtype=torch.float, device=device)  # Match output shape
            label_fake = torch.full((b_size, 1), 0., dtype=torch.float, device=device)  # Match output shape

            output_real = netD(real_images)
            errD_real = criterion(output_real, label_real)
            errD_real.backward()
            D_x = output_real.mean().item()

            noise = torch.randn(b_size, 100, 1, 1, device=device)
            fake_images = netG(noise)

            output_fake = netD(fake_images.detach())
            errD_fake = criterion(output_fake, label_fake)
            errD_fake.backward()
            D_G_z1 = output_fake.mean().item()

            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (2) Update G network
            ###########################
            netG.zero_grad()
            label_real_G = torch.full((b_size, 1), 1., dtype=torch.float, device=device)  # Match output shape
            output_fake_G = netD(fake_images)
            errG = criterion(output_fake_G, label_real_G)
            errG.backward()
            D_G_z2 = output_fake_G.mean().item()
            optimizerG.step()

            if i % 50 == 0:
                print(f'[{epoch}/{num_epochs}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                      f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f}')

        # Save generated images for this epoch
        with torch.no_grad():
            fake_images = netG(fixed_noise)
            save_generated_images(fake_images, epoch)

        end_time = time.time()
        epoch_time = end_time - start_time
        cpu_usage = psutil.cpu_percent()
        mem = psutil.virtual_memory()
        print(f"Epoch {epoch} completed in {epoch_time:.2f} seconds. CPU usage: {cpu_usage}%. Memory usage: {mem.percent}%")

    print("Training finished.")

if __name__ == '__main__':
    mp.freeze_support()
    main()
