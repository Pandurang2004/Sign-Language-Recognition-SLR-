import numpy as np
import os
from utils.model_trainer import ModelTrainer
from config import GESTURES

def load_patient_data(patient_id):
    """Load all data for a patient"""
    patient_path = f"dataset/patients/{patient_id}"
    
    if not os.path.exists(patient_path):
        print(f"Patient {patient_id} not found!")
        return None, None
    
    training_data = []
    training_labels = []
    
    for gesture_index, gesture in enumerate(GESTURES):
        gesture_path = f"{patient_path}/gestures/{gesture}"
        if os.path.exists(gesture_path):
            sample_files = [f for f in os.listdir(gesture_path) if f.endswith('.npy')]
            for sample_file in sample_files:
                features = np.load(f"{gesture_path}/{sample_file}")
                training_data.append(features)
                training_labels.append(gesture_index)
    
    return np.array(training_data), np.array(training_labels)

def train_patient_model(patient_id):
    """Train model for specific patient"""
    print(f"Training model for patient: {patient_id}")
    
    # Load data
    training_data, training_labels = load_patient_data(patient_id)
    
    if training_data is None or len(training_data) == 0:
        print("No training data found!")
        return
    
    print(f"Training on {len(training_data)} samples...")
    
    # Train model
    trainer = ModelTrainer()
    history, model_path, tflite_path = trainer.train_patient_model(
        patient_id, training_data, training_labels
    )
    
    print(f"Model trained successfully!")
    print(f"Keras model: {model_path}")
    print(f"TFLite model: {tflite_path}")
    print(f"Final accuracy: {history.history['accuracy'][-1]:.2%}")

if __name__ == "__main__":
    # Train for first patient as example
    patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
    if patients:
        train_patient_model(patients[0])
    else:
        print("No patients found! Run collect_dataset.py first.")