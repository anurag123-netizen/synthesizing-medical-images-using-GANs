# How to Run the Medical Image GAN Project

## Setup

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Unix or MacOS
source venv/bin/activate
```

2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Training the GAN Model

Run the training script to train the GAN on the medical images dataset:

```bash
python train_gan.py
```

- This will train the GAN for 10 epochs by default.
- The dataset should be located in `data/medical_images` folder.
- The trained model weights will be saved as `best_brain_tumor_generator.pth`.
- During training, generated images will be saved in the `output_images` folder.

## Generating Synthetic Images

After training, generate synthetic brain tumor images using:

```bash
python synthesize_brain_tumors.py --num_images 10
```

- This will generate 10 synthetic images.
- The images will be saved in the `synthetic_brain_tumors` directory.

## Notes

- Make sure you have a compatible GPU and CUDA installed for faster training, otherwise CPU will be used.
- You can adjust hyperparameters like number of epochs, batch size, and number of images to generate by modifying the scripts or passing command line arguments.

## Additional Scripts

- `train_classification.py`: For training classification models (if applicable).
- `evaluation.py`: For evaluating models.
- `web_app.py`: For running any web interface (if implemented).

For any issues or questions, please refer to the source code comments or ask for support.
