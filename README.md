# deepfake-v2

A binary real-vs-fake face image classifier written in PyTorch. `main.ipynb` loads the "Real and Fake Face Detection" image set (real faces vs. Photoshop-edited fakes graded easy, mid and hard) and resizes the images to 128x128. It trains a small two-layer CNN, saves the weights to `model.pth` and runs predictions on individual external images. Markdown notes in the notebook record an earlier plan to deploy the model on an FPGA with Xilinx Vitis AI / HLS. A later cell says "change of plans", and the code that follows is a plain PyTorch implementation.

## Model

`SimpleCNN` (PyTorch):

```
Conv2d(3->32, 3x3, pad 1) -> ReLU -> MaxPool(2)
Conv2d(32->64, 3x3, pad 1) -> ReLU -> MaxPool(2)
Flatten (64*32*32) -> Linear(128) -> ReLU -> Dropout(0.5) -> Linear(2)
```

- Input: 128x128 BGR image (read with OpenCV), scaled to [0, 1], in (N, C, H, W) layout
- Output classes: `0 = fake`, `1 = real`
- Training: `CrossEntropyLoss`, Adam (lr 0.001), batch size 32, 10 epochs
- The trained weights (`state_dict`) are saved to `model.pth` (~34 MB)

The notebook records a training loss of 0.76 at epoch 1 and 0.55 at epoch 10, and a reported accuracy of **75.0%** (see the limitations below for why this figure is optimistic).

## Tech stack

Python, PyTorch, torchvision, OpenCV, NumPy, scikit-learn, Matplotlib, Jupyter. The notebook also imports TensorFlow / Keras, but the final model does not use them.

## Project structure

```
.
├── main.ipynb                       # data loading, SimpleCNN, training, evaluation, saving, single-image prediction
├── model.pth                        # trained SimpleCNN weights
├── archive/
│   ├── real_and_fake_face/                          # training set
│   │   ├── training_real/   (1081 .jpg)
│   │   └── training_fake/   (960 .jpg, easy/mid/hard)
│   └── real_and_fake_face_detection/
│       └── real_and_fake_face/                      # used as the "test" set
│           ├── training_real/
│           └── training_fake/
└── *.jpg / *.png                    # sample images used for ad-hoc predictions
```

## Setup

```bash
pip install torch torchvision opencv-python numpy scikit-learn matplotlib jupyter
```

## Usage

### Train / evaluate

```bash
jupyter notebook main.ipynb
```

Skip the exploratory cells that reference `archive(1)`. Run the data loading cell (which uses `archive/real_and_fake_face`), the test-set cell, then the model, training, evaluation and saving cells.

> The test-set cell hardcodes an absolute path (`/home/waasi/.../archive/real_and_fake_face_detection/real_and_fake_face`). Change it to `archive/real_and_fake_face_detection/real_and_fake_face` before running.

### Predict on a single image

Define `SimpleCNN` (copy the class from the notebook), then:

```python
import cv2, torch

model = SimpleCNN()
model.load_state_dict(torch.load("model.pth"))
model.eval()

img = cv2.resize(cv2.imread("path/to/face.jpg"), (128, 128)) / 255.0
x = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
with torch.no_grad():
    pred = model(x).argmax(1).item()
print("real" if pred == 1 else "fake")
```

## Known limitations

- **The evaluation is not held out.** The "test" folder (`real_and_fake_face_detection/real_and_fake_face`) contains the same images as the training folder, plus one extra image. The 75% accuracy is therefore essentially training accuracy, not generalization. A proper train/validation split, for example with `sklearn.model_selection.train_test_split` (already imported), is needed.
- The model is small, trains for only 10 epochs and uses no data augmentation. External images are classified by resizing the whole picture, with no face detection or cropping.
- The FPGA / Vitis AI deployment described in the notes is not implemented.
- The repo commits the full dataset (~4,000 images) and the model weights directly rather than using Git LFS. It also contains empty placeholder `.py` files.
