from dataset import get_medical_image_dataloader

# Test dataset loading
dataloader = get_medical_image_dataloader("data/medical_images", batch_size=2, num_workers=0, grayscale=False, use_flat=True)

print("Dataset loaded successfully!")
print(f"Number of batches: {len(dataloader)}")

# Get one batch
for images, labels in dataloader:
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")
    break
