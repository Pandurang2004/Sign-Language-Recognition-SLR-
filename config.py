# Configuration settings
import os
import json

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "patients")
MODELS_DIR = os.path.join(BASE_DIR, "models")
UTILS_DIR = os.path.join(BASE_DIR, "utils")

# No pre-defined gestures - completely dynamic
GESTURES = []  # Will be loaded from patient config

# Model configuration
MODEL_CONFIG = {
    "input_shape": 63,  # 21 landmarks * 3 coordinates
    "hidden_layers": [64, 128, 64],
    "dropout_rates": [0.3, 0.3, 0.2],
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

def get_patient_gestures(patient_id):
    """Load gestures for specific patient"""
    config_path = f"dataset/patients/{patient_id}/gesture_config.json"
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config.get('gestures', [])
    return []

def save_patient_gestures(patient_id, gestures):
    """Save gestures for specific patient"""
    config_path = f"dataset/patients/{patient_id}/gesture_config.json"
    config = {
        "gestures": gestures,
        "last_updated": "2024-01-04"
    }
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)