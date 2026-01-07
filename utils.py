import os
import torch
import torchvision.utils as vutils

def rgb_to_ycbcr(rgb):
    """
    Convert RGB tensor to YCbCr tensor.
    Assumes input is in range [0, 1].
    """
    r, g, b = rgb[:, 0:1, :, :], rgb[:, 1:2, :, :], rgb[:, 2:3, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)

def ycbcr_to_rgb(ycbcr):
    """
    Convert YCbCr tensor to RGB tensor.
    Assumes input is in range [0, 1].
    """
    y, cb, cr = ycbcr[:, 0:1, :, :], ycbcr[:, 1:2, :, :], ycbcr[:, 2:3, :, :]
    cb = cb - 0.5
    cr = cr - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1)

def save_generated_images(images, epoch, output_dir='output_images'):
    """
    Save generated images to the output directory.
    Assumes images are in [-1, 1] range (Tanh output).
    """
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f'generated_epoch_{epoch}.png')

    # For Tanh output in [-1, 1], use normalize=True with value_range=(-1, 1)
    vutils.save_image(images, filename, normalize=True, value_range=(-1, 1), nrow=8)
    print(f"Saved generated images to {filename}")
