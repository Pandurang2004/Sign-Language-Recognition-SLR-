# Configuration settings
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "patients")
MODELS_DIR = os.path.join(BASE_DIR, "models")
UTILS_DIR = os.path.join(BASE_DIR, "utils")

# Gesture configuration
GESTURES = [
    "hungry", "thirsty", "toilet", "pain",
    "help", "yes", "no", "medicine"
]

# Model configuration
MODEL_CONFIG = {
    "input_shape": 63,  # 21 landmarks * 3 coordinates
    "hidden_layers": [64, 128, 64],
    "dropout_rates": [0.3, 0.3, 0.2],
    "output_units": len(GESTURES),
    "learning_rate": 0.001
}

# Training configuration
TRAINING_CONFIG = {
    "epochs": 50,
    "batch_size": 32,
    "validation_split": 0.2,
    "early_stopping_patience": 15
}

# Detection configuration
DETECTION_CONFIG = {
    "min_confidence": 0.7,
    "smoothing_window": 5,
    "min_detection_confidence": 0.7,
    "min_tracking_confidence": 0.5
}