# Sign Language Detection System

[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green.svg)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange.svg)](https://scikit-learn.org/)

A real-time sign language gesture recognition application that uses a k-Near­est Neighbors classifier and a webcam. The project currently recognizes:

- Hello
- I Love You
- No
- Thank You
- Yes

## Features

- Live webcam-based prediction
- Image preprocessing with OpenCV
- Trained `KNeighborsClassifier` model
- Dataset collection utility
- Model retraining script
- Windows setup instructions

## Project Structure

```text
sign_language_detection/
├── capture_images.py             # Capture dataset images
├── train_model.py                # Train and save the classifier
├── real_time_detection.py        # Run webcam prediction
├── sign_language_model2.pkl      # Pretrained model
├── requirements.txt
├── dataset/
│   ├── hello/
│   ├── i_love_you/
│   ├── no/
│   ├── thank_you/
│   └── yes/
├── instructions.txt
└── system_details.txt
```

## Requirements

- Windows 10 or 11
- Python 3.9
- Webcam
- Internet access for package installation

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/<your-username>/sign-language-detection.git
cd sign-language-detection
```

### 2. Create and activate a virtual environment

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Run real-time detection:

```powershell
python real_time_detection.py
```

A webcam window will display the predicted label. Press `q` to exit.

To capture additional dataset images:

```powershell
python capture_images.py
```

To retrain the model:

```powershell
python train_model.py
```

Retraining saves the classifier as `sign_language_model2.pkl`.

## How It Works

1. The webcam provides a live BGR image.
2. The image is resized to 64 × 64 pixels.
3. The pixels are flattened into a feature vector.
4. The k-NN classifier predicts the matching gesture class.
5. The predicted label is displayed on the video frame.

## Dataset

The dataset contains 50 JPG images organized into five class directories. The application expects images to remain inside these directories:

```text
dataset/hello
dataset/i_love_you
dataset/no
dataset/thank_you
dataset/yes
```

For better performance, add more images captured across different backgrounds, hand sizes, angles, and lighting conditions.

## Troubleshooting

- **Camera unavailable:** Close applications using the webcam and verify Windows camera permissions.
- **Module not found:** Activate the virtual environment and install `requirements.txt`.
- **Model compatibility warning:** Use Python 3.9 with scikit-learn 1.5.0 as specified in `requirements.txt`.
- **Wrong predictions:** Capture more representative training samples and retrain the model.

## Limitations

This project uses raw flattened pixel values and k-NN, so its accuracy depends heavily on consistent framing and lighting. It is suitable for a small demonstration or academic project, but a production system would benefit from hand landmark extraction or a convolutional neural network.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
