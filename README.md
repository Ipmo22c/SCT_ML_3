# SVM Classifier for Cats vs Dogs

This project implements a Support Vector Machine (SVM) classifier to classify images of cats and dogs from the Kaggle dataset.

## Dataset Setup

**IMPORTANT:** The Kaggle dataset page is not accessible. Here are **working alternatives**:

### Method 1: Use Your Own Images (Easiest - Works Immediately!)

1. Create folders: `dataset/train/cat/` and `dataset/train/dog/`
2. Download or collect cat images from the internet
3. Download or collect dog images from the internet  
4. Place cat images in `dataset/train/cat/`
5. Place dog images in `dataset/train/dog/`
6. That's it! The SVM script will work with any number of images

### Method 2: Microsoft Research Dataset (Recommended)

1. Visit: **https://www.microsoft.com/en-us/download/details.aspx?id=54765**
2. Download "Cats and Dogs - 12500 images" (or any version)
3. Extract the zip file
4. Copy the `PetImages/Cat` folder contents to `dataset/train/cat/`
5. Copy the `PetImages/Dog` folder contents to `dataset/train/dog/`

### Method 3: Search for Alternative Sources

Search for "cats vs dogs dataset" on:
- Google Dataset Search
- Papers with Code
- Academic repositories
- GitHub (search for "cats-dogs-dataset")

### Dataset Structure

The script automatically detects multiple dataset structures:

**Supported structures:**
- `dataset/train/cat/` and `dataset/train/dog/`
- `dataset/train/Cat/` and `dataset/train/Dog/`
- `dataset/train/PetImages/Cat/` and `dataset/train/PetImages/Dog/` (Microsoft Research dataset)
- `dataset/train/cat.*.jpg` and `dataset/train/dog.*.jpg` (flat structure)

The script will automatically find your images regardless of which structure you use!

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run using the batch file (Windows)
Double-click `run_svm.bat` or run it from the command line.

### Option 2: Run directly with Python
```bash
python svm_cats_dogs.py
```

## How It Works

1. **Feature Extraction**: Uses HOG (Histogram of Oriented Gradients) to extract features from images
2. **Preprocessing**: Resizes images to 128x128 pixels and converts to grayscale
3. **Training**: Trains an SVM with RBF kernel on the extracted features
4. **Evaluation**: Tests the model and displays accuracy, classification report, and confusion matrix
5. **Model Saving**: Saves the trained model and scaler to the `models/` folder

## Configuration

You can modify these parameters in `svm_cats_dogs.py`:

- `MAX_SAMPLES`: Limit the number of samples per class (default: 1000 for faster training)
- `IMAGE_SIZE`: Image resize dimensions (default: 128x128)
- `HOG_*`: HOG feature extraction parameters

## Output

The script will:
- Display training progress
- Show test accuracy and classification metrics
- Save the trained model to `models/svm_model.pkl`
- Save the feature scaler to `models/scaler.pkl`

## Notes

- For the full dataset (25,000 images), training may take 30-60 minutes
- The default setting uses 1000 samples per class for faster initial testing
- Set `MAX_SAMPLES = None` in the script to use the full dataset

