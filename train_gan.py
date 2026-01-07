import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from torch.utils.tensorboard import SummaryWriter
from model import Generator, Discriminator, init_weights
from dataset import get_medical_image_dataloader

# -------------------------
# Config
# -------------------------
batch_size = 4
image_size = 64
nz = 100       # latent vector size
nc = 3         # channels
num_epochs = 500
lr = 1e-4
beta1 = 0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_dir = "data/medical_images/brain_tumor_dataset/yes"
checkpoint_path = "checkpoint.pth"  # single checkpoint file for resume
output_dir = "output_images"
os.makedirs(output_dir, exist_ok=True)

# Logging / intervals
log_interval = 50            # print every N batches
image_every_n_epochs = 1     # save generated images every N epochs
save_every_n_epochs = 1      # save checkpoint every N epochs

# Label smoothing
real_label_val = 0.9
fake_label_val = 0.0

# -------------------------
# Dataset & Dataloader
# -------------------------
dataloader = get_medical_image_dataloader(
    data_dir=data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True,
    grayscale=False,
    num_workers=0,
    use_flat=True
)

# -------------------------
# Models
# -------------------------
netG = Generator(latent_dim=nz, channels=nc).to(device)
netD = Discriminator(channels=nc).to(device)

# Initialize weights only if there is no checkpoint to load.
if not os.path.exists(checkpoint_path):
    netG.apply(init_weights)
    netD.apply(init_weights)

# Optimizers and loss
criterion = nn.BCEWithLogitsLoss()
optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

start_epoch = 0

# Resume from checkpoint if available
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # backward-compatible checks
    if 'netG' in checkpoint and 'netD' in checkpoint:
        netG.load_state_dict(checkpoint['netG'])
        netD.load_state_dict(checkpoint['netD'])
    else:
        # maybe single-file saved netG weights
        try:
            netG.load_state_dict(torch.load(checkpoint_path, map_location=device))
            print("Loaded generator weights only (legacy).")
        except Exception:
            print("Checkpoint found but couldn't load recognized keys.")
    if 'optG' in checkpoint and 'optD' in checkpoint:
        optimizerG.load_state_dict(checkpoint['optG'])
        optimizerD.load_state_dict(checkpoint['optD'])
        # move optimizer tensors to device
        for state in optimizerG.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        for state in optimizerD.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
    start_epoch = checkpoint.get('epoch', 0)
    print(f"Resumed from checkpoint: start_epoch={start_epoch}")

# Fixed noise for visualization
fixed_noise = torch.randn(64, nz, 1, 1, device=device)

# TensorBoard writer
writer = SummaryWriter()

G_losses = []
D_losses = []

# -------------------------
# Training loop
# -------------------------
print("Starting training...")
try:
    for epoch in range(start_epoch, num_epochs):
        for i, (real_images, _) in enumerate(dataloader):
            netD.train()
            netG.train()

            real_images = real_images.to(device)
            b_size = real_images.size(0)

            ############################
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            ############################
            netD.zero_grad()

            # Real batch
            labels_real = torch.full((b_size,), real_label_val, dtype=torch.float, device=device)
            output_real = netD(real_images).view(-1)
            errD_real = criterion(output_real, labels_real)
            errD_real.backward()
            D_x = output_real.mean().item()

            # Fake batch
            noise = torch.randn(b_size, nz, 1, 1, device=device)
            fake_images = netG(noise)
            labels_fake = torch.full((b_size,), fake_label_val, dtype=torch.float, device=device)
            output_fake = netD(fake_images.detach()).view(-1)
            errD_fake = criterion(output_fake, labels_fake)
            errD_fake.backward()
            D_G_z1 = output_fake.mean().item()

            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (2) Update G network: maximize log(D(G(z)))  <=> minimize BCEWithLogitsLoss(D(G(z)), 1)
            ############################
            netG.zero_grad()
            # Trick: label real for generator loss
            labels_gen = torch.full((b_size,), real_label_val, dtype=torch.float, device=device)
            output_gen = netD(fake_images).view(-1)
            errG = criterion(output_gen, labels_gen)
            errG.backward()
            D_G_z2 = output_gen.mean().item()
            optimizerG.step()

            # Save losses
            G_losses.append(errG.item())
            D_losses.append(errD.item())

            # Logging
            global_step = epoch * len(dataloader) + i
            writer.add_scalar('Loss/Generator', errG.item(), global_step)
            writer.add_scalar('Loss/Discriminator', errD.item(), global_step)
            writer.add_scalar('D(x)', D_x, global_step)
            writer.add_scalar('D(G(z))_before_step', D_G_z1, global_step)
            writer.add_scalar('D(G(z))_after_step', D_G_z2, global_step)

            if i % log_interval == 0:
                print(f"[Epoch {epoch+1}/{num_epochs}] Batch {i+1}/{len(dataloader)} "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} "
                      f"D(x): {D_x:.4f} D(G): {D_G_z1:.4f}/{D_G_z2:.4f}")

        # End of epoch actions: save images & checkpoint periodically
        if (epoch + 1) % image_every_n_epochs == 0:
            netG.eval()
            with torch.no_grad():
                fake = netG(fixed_noise).detach().cpu()
            img_path = os.path.join(output_dir, f'generated_epoch_{epoch+1}.png')
            vutils.save_image(fake, img_path, normalize=True, nrow=8)
            # also log to tensorboard
            grid = vutils.make_grid(fake, nrow=8, normalize=True)
            writer.add_image('Generated', grid, epoch+1)
            print(f"Saved generated images to {img_path}")

        # Save checkpoint
        if (epoch + 1) % save_every_n_epochs == 0:
            checkpoint = {
                'epoch': epoch + 1,
                'netG': netG.state_dict(),
                'netD': netD.state_dict(),
                'optG': optimizerG.state_dict(),
                'optD': optimizerD.state_dict(),
                'G_losses': G_losses,
                'D_losses': D_losses
            }
            torch.save(checkpoint, checkpoint_path)
            # Also save separate best file names if you want
            torch.save(netG.state_dict(), f'generator_epoch_{epoch+1}.pth')
            torch.save(netD.state_dict(), f'discriminator_epoch_{epoch+1}.pth')
            print(f"Saved checkpoint and models at epoch {epoch+1}")

except KeyboardInterrupt:
    # Ensure we can reference the last epoch even if interrupted early
    last_epoch = locals().get('epoch', start_epoch)
    print(f"\nTraining interrupted by user at epoch {last_epoch+1}. Saving checkpoint...")

    # Save a graceful checkpoint
    checkpoint = {
        'epoch': last_epoch + 1,
        'netG': netG.state_dict(),
        'netD': netD.state_dict(),
        'optG': optimizerG.state_dict(),
        'optD': optimizerD.state_dict(),
        'G_losses': G_losses,
        'D_losses': D_losses
    }
    torch.save(checkpoint, checkpoint_path.replace('.pth', f'_interrupted_epoch_{last_epoch+1}.pth'))

    # Save generated preview
    netG.eval()
    with torch.no_grad():
        fake = netG(fixed_noise).detach().cpu()
    interrupted_img = os.path.join(output_dir, f'generated_epoch_{last_epoch+1}_interrupted.png')
    vutils.save_image(fake, interrupted_img, normalize=True, nrow=8)
    print(f"Saved interrupted models and image to {interrupted_img}")
    writer.close()
    raise

# Save final models / close writer
torch.save(netG.state_dict(), 'best_brain_tumor_generator.pth')
torch.save(netD.state_dict(), 'best_brain_tumor_discriminator.pth')
torch.save({
    'epoch': num_epochs,
    'netG': netG.state_dict(),
    'netD': netD.state_dict(),
    'optG': optimizerG.state_dict(),
    'optD': optimizerD.state_dict(),
    'G_losses': G_losses,
    'D_losses': D_losses
}, checkpoint_path.replace('.pth', '_final.pth'))

print("Training completed!")
writer.close()
