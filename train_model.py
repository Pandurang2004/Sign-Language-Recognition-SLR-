import numpy as np
import os
import json
from utils.model_trainer import ModelTrainer
from config import get_patient_gestures

def load_patient_data(patient_id):
    """Load all data for a patient"""
    gestures = get_patient_gestures(patient_id)
    
    if not gestures:
        print("❌ No gestures defined for this patient!")
        return None, None
    
    patient_path = f"dataset/patients/{patient_id}"
    
    training_data = []
    training_labels = []
    
    for gesture_index, gesture in enumerate(gestures):
        gesture_path = f"{patient_path}/gestures/{gesture}"
        if os.path.exists(gesture_path):
            sample_files = [f for f in os.listdir(gesture_path) if f.endswith('.npy')]
            for sample_file in sample_files:
                features = np.load(f"{gesture_path}/{sample_file}")
                training_data.append(features)
                training_labels.append(gesture_index)
    
    return np.array(training_data), np.array(training_labels), gestures

def train_patient_model(patient_id):
    """Train model for specific patient"""
    print(f"Training model for patient: {patient_id}")
    
    # Load data
    training_data, training_labels, gestures = load_patient_data(patient_id)
    
    if training_data is None or len(training_data) == 0:
        print("No training data found!")
        return
    
    print(f"📊 Training Statistics:")
    print(f"   • Gestures: {len(gestures)}")
    print(f"   • Total samples: {len(training_data)}")
    print(f"   • Gesture list: {', '.join(gestures)}")
    
    # Train model
    trainer = ModelTrainer()
    history, model_path, tflite_path = trainer.train_patient_model(
        patient_id, training_data, training_labels
    )
    
    if history:
        print(f"\n🎉 Model trained successfully!")
        print(f"💾 Keras model: {model_path}")
        print(f"💾 TFLite model: {tflite_path}")
        print(f"📈 Final accuracy: {history.history['accuracy'][-1]:.2%}")
        print(f"🎯 Can recognize: {len(gestures)} custom gestures")

if __name__ == "__main__":
    patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
    if patients:
        train_patient_model(patients[0])
    else:
        print("No patients found! Run collect_dataset.py first.")