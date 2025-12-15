"""
SVM Classifier for Cats vs Dogs Image Classification
Uses HOG (Histogram of Oriented Gradients) features for image representation
"""

import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Visualization imports
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-darkgrid')

# Configuration
IMAGE_SIZE = (128, 128)  # Resize images to this size
HOG_WIN_SIZE = (64, 64)
HOG_BLOCK_SIZE = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL_SIZE = (8, 8)
HOG_NBINS = 9

def extract_hog_features(image_path):
    """
    Extract HOG (Histogram of Oriented Gradients) features from an image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        HOG feature vector
    """
    try:
        # Read and resize image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img = cv2.resize(img, IMAGE_SIZE)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calculate HOG descriptor
        hog = cv2.HOGDescriptor(
            _winSize=HOG_WIN_SIZE,
            _blockSize=HOG_BLOCK_SIZE,
            _blockStride=HOG_BLOCK_STRIDE,
            _cellSize=HOG_CELL_SIZE,
            _nbins=HOG_NBINS
        )
        
        features = hog.compute(gray)
        return features.flatten()
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def load_dataset(data_dir, max_samples_per_class=None):
    """
    Load images and extract features from the dataset
    
    Args:
        data_dir: Directory containing 'train' folder with cat and dog images
        max_samples_per_class: Maximum number of samples per class (None for all)
        
    Returns:
        X: Feature matrix
        y: Label vector (0 for cat, 1 for dog)
    """
    train_dir = os.path.join(data_dir, 'train')
    
    if not os.path.exists(train_dir):
        raise FileNotFoundError(
            f"Training directory not found: {train_dir}\n"
            "Please ensure the dataset is extracted with the following structure:\n"
            "dataset/\n"
            "  train/\n"
            "    cat/ or PetImages/Cat/\n"
            "    dog/ or PetImages/Dog/\n"
        )
    
    # Try multiple possible directory structures
    possible_cat_dirs = [
        os.path.join(train_dir, 'cat'),  # dataset/train/cat/
        os.path.join(train_dir, 'Cat'),  # dataset/train/Cat/
        os.path.join(train_dir, 'PetImages', 'Cat'),  # dataset/train/PetImages/Cat/
        os.path.join(train_dir, 'PetImages', 'cat'),  # dataset/train/PetImages/cat/
    ]
    
    possible_dog_dirs = [
        os.path.join(train_dir, 'dog'),  # dataset/train/dog/
        os.path.join(train_dir, 'Dog'),  # dataset/train/Dog/
        os.path.join(train_dir, 'PetImages', 'Dog'),  # dataset/train/PetImages/Dog/
        os.path.join(train_dir, 'PetImages', 'dog'),  # dataset/train/PetImages/dog/
    ]
    
    # Find existing directories
    cat_dir = None
    dog_dir = None
    
    for path in possible_cat_dirs:
        if os.path.exists(path):
            cat_dir = path
            print(f"Found cat images in: {path}")
            break
    
    for path in possible_dog_dirs:
        if os.path.exists(path):
            dog_dir = path
            print(f"Found dog images in: {path}")
            break
    
    if cat_dir is None or dog_dir is None:
        # Try alternative structure: all images in train/ with cat.*.jpg and dog.*.jpg naming
        print("Trying alternative dataset structure (all images in train/ folder)...")
        return load_dataset_alternative_structure(train_dir, max_samples_per_class)
    
    X = []
    y = []
    
    # Load cat images
    cat_files = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if max_samples_per_class:
        cat_files = cat_files[:max_samples_per_class]
    
    print(f"Loading {len(cat_files)} cat images...")
    for filename in tqdm(cat_files, desc="Processing cats"):
        img_path = os.path.join(cat_dir, filename)
        features = extract_hog_features(img_path)
        if features is not None:
            X.append(features)
            y.append(0)  # 0 for cat
    
    # Load dog images
    dog_files = [f for f in os.listdir(dog_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if max_samples_per_class:
        dog_files = dog_files[:max_samples_per_class]
    
    print(f"Loading {len(dog_files)} dog images...")
    for filename in tqdm(dog_files, desc="Processing dogs"):
        img_path = os.path.join(dog_dir, filename)
        features = extract_hog_features(img_path)
        if features is not None:
            X.append(features)
            y.append(1)  # 1 for dog
    
    return np.array(X), np.array(y)

def load_dataset_alternative_structure(train_dir, max_samples_per_class=None):
    """
    Load dataset when all images are in train/ folder with cat.*.jpg and dog.*.jpg naming
    """
    X = []
    y = []
    
    all_files = [f for f in os.listdir(train_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    cat_files = [f for f in all_files if f.lower().startswith('cat.')]
    dog_files = [f for f in all_files if f.lower().startswith('dog.')]
    
    if max_samples_per_class:
        cat_files = cat_files[:max_samples_per_class]
        dog_files = dog_files[:max_samples_per_class]
    
    print(f"Loading {len(cat_files)} cat images...")
    for filename in tqdm(cat_files, desc="Processing cats"):
        img_path = os.path.join(train_dir, filename)
        features = extract_hog_features(img_path)
        if features is not None:
            X.append(features)
            y.append(0)  # 0 for cat
    
    print(f"Loading {len(dog_files)} dog images...")
    for filename in tqdm(dog_files, desc="Processing dogs"):
        img_path = os.path.join(train_dir, filename)
        features = extract_hog_features(img_path)
        if features is not None:
            X.append(features)
            y.append(1)  # 1 for dog
    
    return np.array(X), np.array(y)

def train_svm(X_train, y_train):
    """
    Train SVM classifier
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained SVM model
    """
    print("\n" + "="*60)
    print("Training SVM classifier...")
    print("="*60)
    print(f"Training samples: {len(X_train)}")
    print(f"Feature dimensions: {X_train.shape[1]}")
    print("\nThis may take several minutes. Please wait...")
    print("Using Linear kernel for faster training...")
    print("="*60)
    
    # Standardize features
    print("\n[1/3] Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    print("✓ Feature standardization complete")
    
    # Create and train SVM
    # Using Linear kernel for faster training (can switch to 'rbf' for better accuracy but slower)
    print("\n[2/3] Training SVM classifier...")
    print("(This is the slowest step - please be patient...)")
    
    # Use linear kernel for speed, or 'rbf' for better accuracy (but much slower)
    svm = SVC(kernel='linear', C=1.0, random_state=42, verbose=True, max_iter=1000)
    
    print("Training in progress...")
    svm.fit(X_train_scaled, y_train)
    print("✓ Training complete!")
    
    return svm, scaler

def plot_confusion_matrix(y_test, y_pred):
    """Plot confusion matrix visualization"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Cat', 'Dog'], 
                yticklabels=['Cat', 'Dog'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('Actual Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    # Save figure
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/confusion_matrix.png", dpi=300, bbox_inches='tight')
    print("✓ Confusion matrix saved to results/confusion_matrix.png")
    plt.show()

def plot_sample_predictions(model, scaler, dataset_dir, X_test, y_test, y_pred, num_samples=12):
    """Visualize sample predictions with actual images"""
    print("\n[INFO] Loading sample images for visualization...")
    
    # Get a random sample of test indices
    sample_indices = np.random.choice(len(y_test), min(num_samples, len(y_test)), replace=False)
    
    # Load original images
    train_dir = os.path.join(dataset_dir, 'train')
    
    # Find cat and dog directories
    possible_cat_dirs = [
        os.path.join(train_dir, 'cat'),
        os.path.join(train_dir, 'Cat'),
        os.path.join(train_dir, 'PetImages', 'Cat'),
        os.path.join(train_dir, 'PetImages', 'cat'),
    ]
    possible_dog_dirs = [
        os.path.join(train_dir, 'dog'),
        os.path.join(train_dir, 'Dog'),
        os.path.join(train_dir, 'PetImages', 'Dog'),
        os.path.join(train_dir, 'PetImages', 'dog'),
    ]
    
    cat_dir = None
    dog_dir = None
    for path in possible_cat_dirs:
        if os.path.exists(path):
            cat_dir = path
            break
    for path in possible_dog_dirs:
        if os.path.exists(path):
            dog_dir = path
            break
    
    if cat_dir is None or dog_dir is None:
        print("[WARNING] Could not find image directories for visualization")
        return
    
    # Get file lists
    cat_files = sorted([f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    dog_files = sorted([f for f in os.listdir(dog_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    # Create visualization
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    class_names = ['Cat', 'Dog']
    colors = {'correct': 'green', 'incorrect': 'red'}
    images_loaded = 0
    
    for idx, test_idx in enumerate(sample_indices):
        if idx >= len(axes) or images_loaded >= num_samples:
            break
            
        actual_label = y_test[test_idx]
        predicted_label = y_pred[test_idx]
        is_correct = (actual_label == predicted_label)
        
        # Load a random image from the appropriate class
        try:
            if actual_label == 0:  # Cat
                img_file = np.random.choice(cat_files)
                img_path = os.path.join(cat_dir, img_file)
            else:  # Dog
                img_file = np.random.choice(dog_files)
                img_path = os.path.join(dog_dir, img_file)
            
            img = cv2.imread(img_path)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # Resize for display
                img_rgb = cv2.resize(img_rgb, (128, 128))
                axes[idx].imshow(img_rgb)
                
                # Set title with prediction result
                title_color = colors['correct'] if is_correct else colors['incorrect']
                title = f"Actual: {class_names[actual_label]}\n"
                title += f"Predicted: {class_names[predicted_label]}"
                if is_correct:
                    title += " ✓"
                else:
                    title += " ✗"
                
                axes[idx].set_title(title, color=title_color, fontweight='bold', fontsize=10)
                axes[idx].axis('off')
                images_loaded += 1
        except Exception as e:
            axes[idx].axis('off')
            continue
    
    # Hide unused subplots
    for idx in range(images_loaded, len(axes)):
        axes[idx].axis('off')
    
    if images_loaded > 0:
        plt.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', 
                     fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save figure
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/sample_predictions.png", dpi=300, bbox_inches='tight')
        print("✓ Sample predictions saved to results/sample_predictions.png")
        plt.show()
    else:
        print("[WARNING] Could not load images for visualization")

def evaluate_model(model, scaler, X_test, y_test, dataset_dir=None):
    """
    Evaluate the trained model with visualizations
    
    Args:
        model: Trained SVM model
        scaler: Feature scaler
        X_test: Test features
        y_test: Test labels
        dataset_dir: Dataset directory for loading images (optional)
    """
    print("\n" + "="*60)
    print("Evaluating model...")
    print("="*60)
    
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'='*50}\n")
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"\nTrue Negatives (Cat->Cat): {cm[0][0]}")
    print(f"False Positives (Cat->Dog): {cm[0][1]}")
    print(f"False Negatives (Dog->Cat): {cm[1][0]}")
    print(f"True Positives (Dog->Dog): {cm[1][1]}")
    
    # Create visualizations
    print("\n" + "="*60)
    print("Creating visualizations...")
    print("="*60)
    
    try:
        plot_confusion_matrix(y_test, y_pred)
        if dataset_dir:
            plot_sample_predictions(model, scaler, dataset_dir, X_test, y_test, y_pred)
    except Exception as e:
        print(f"[WARNING] Could not create visualizations: {e}")
        print("Text results are still available above.")

def main():
    """
    Main function to run the SVM classifier
    """
    print("="*60)
    print("SVM Classifier for Cats vs Dogs")
    print("="*60)
    
    # Dataset directory - adjust this path as needed
    dataset_dir = "dataset"
    
    # Check if dataset exists
    if not os.path.exists(dataset_dir):
        print(f"\nERROR: Dataset directory '{dataset_dir}' not found!")
        print("\nPlease download the dataset from:")
        print("https://www.kaggle.com/c/dogs-vs-cats/data")
        print("\nAfter downloading, extract it so the structure is:")
        print("dataset/")
        print("  train/")
        print("    cat.0.jpg, cat.1.jpg, ... (or cat/ subfolder)")
        print("    dog.0.jpg, dog.1.jpg, ... (or dog/ subfolder)")
        return
    
    # Load dataset (limit samples for faster training - remove limit for full dataset)
    print("\nLoading dataset and extracting features...")
    print("Note: This may take several minutes for the full dataset...")
    MAX_SAMPLES = 200  # Limit to 200 per class for faster training/testing (increase to 500-1000 for better accuracy, or None for full dataset)
    
    try:
        X, y = load_dataset(dataset_dir, max_samples_per_class=MAX_SAMPLES)
    except FileNotFoundError as e:
        print(f"\n{e}")
        return
    
    if len(X) == 0:
        print("ERROR: No images found in the dataset!")
        return
    
    print(f"\nLoaded {len(X)} images")
    print(f"Features shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y)} (0=Cat, 1=Dog)")
    
    # Split dataset
    print("\nSplitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Train SVM
    svm, scaler = train_svm(X_train, y_train)
    
    # Evaluate
    evaluate_model(svm, scaler, X_test, y_test, dataset_dir=dataset_dir)
    
    # Save model
    print("\nSaving model...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(svm, "models/svm_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Model saved to models/svm_model.pkl")
    print("Scaler saved to models/scaler.pkl")
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()

