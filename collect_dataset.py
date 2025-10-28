import cv2
import numpy as np
import os
import json
from datetime import datetime
from utils.feature_extractor import FeatureExtractor
from config import GESTURES

class DatasetCollector:
    def __init__(self):
        self.feature_extractor = FeatureExtractor()
        self.setup_directories()
    
    def setup_directories(self):
        """Create necessary directories"""
        os.makedirs("dataset/patients", exist_ok=True)
        
        # Create dataset info file if it doesn't exist
        dataset_info_path = "dataset/dataset_info.json"
        if not os.path.exists(dataset_info_path):
            dataset_info = {
                "created_date": datetime.now().isoformat(),
                "total_patients": 0,
                "total_samples": 0,
                "gestures": GESTURES,
                "description": "Parkinson's Sign Language Dataset"
            }
            with open(dataset_info_path, 'w') as f:
                json.dump(dataset_info, f, indent=2)
    
    def create_patient(self, patient_name, patient_info=None):
        """Create new patient profile"""
        patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
        patient_id = f"patient_{len(patients) + 1:03d}"
        patient_path = f"dataset/patients/{patient_id}"
        
        os.makedirs(patient_path, exist_ok=True)
        os.makedirs(f"{patient_path}/gestures", exist_ok=True)
        
        # Create gesture subfolders
        for gesture in GESTURES:
            os.makedirs(f"{patient_path}/gestures/{gesture}", exist_ok=True)
        
        # Create patient info
        default_info = {
            "patient_id": patient_id,
            "name": patient_name,
            "created_date": datetime.now().isoformat(),
            "parkinsons_stage": "unknown",
            "samples_per_gesture": {},
            "total_samples": 0
        }
        
        if patient_info:
            default_info.update(patient_info)
        
        with open(f"{patient_path}/info.json", 'w') as f:
            json.dump(default_info, f, indent=2)
        
        self.update_dataset_info()
        return patient_id
    
    def collect_data(self, patient_id, samples_per_gesture=20):
        """Collect gesture data for patient"""
        patient_path = f"dataset/patients/{patient_id}"
        
        if not os.path.exists(patient_path):
            print(f"Patient {patient_id} not found!")
            return
        
        with open(f"{patient_path}/info.json", 'r') as f:
            patient_info = json.load(f)
        
        print(f"Collecting data for: {patient_info['name']}")
        
        cap = cv2.VideoCapture(0)
        
        for gesture in GESTURES:
            print(f"\nTraining: {gesture.upper()}")
            print("Press SPACE to capture, 'n' for next, 'q' to quit")
            
            samples_collected = 0
            gesture_path = f"{patient_path}/gestures/{gesture}"
            
            while samples_collected < samples_per_gesture:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                features, landmarks = self.feature_extractor.extract_landmarks(frame)
                
                # Display UI
                cv2.putText(frame, f"Gesture: {gesture.upper()}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Samples: {samples_collected}/{samples_per_gesture}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                if landmarks:
                    self.feature_extractor.draw_landmarks(frame, landmarks)
                    cv2.putText(frame, "Hand detected - Ready!", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                cv2.imshow('Data Collection', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' ') and features is not None:
                    sample_id = len(os.listdir(gesture_path)) + 1
                    np.save(f"{gesture_path}/sample_{sample_id:03d}.npy", features)
                    samples_collected += 1
                    print(f"  Sample {samples_collected} captured")
                
                elif key == ord('n'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
        
        cap.release()
        cv2.destroyAllWindows()
        self.update_patient_info(patient_id)
        print(f"Data collection completed for {patient_info['name']}!")
    
    def update_patient_info(self, patient_id):
        """Update patient sample counts"""
        patient_path = f"dataset/patients/{patient_id}"
        info_file = f"{patient_path}/info.json"
        
        with open(info_file, 'r') as f:
            patient_info = json.load(f)
        
        total_samples = 0
        samples_count = {}
        
        for gesture in GESTURES:
            gesture_path = f"{patient_path}/gestures/{gesture}"
            if os.path.exists(gesture_path):
                count = len([f for f in os.listdir(gesture_path) if f.endswith('.npy')])
                samples_count[gesture] = count
                total_samples += count
        
        patient_info['samples_per_gesture'] = samples_count
        patient_info['total_samples'] = total_samples
        patient_info['last_updated'] = datetime.now().isoformat()
        
        with open(info_file, 'w') as f:
            json.dump(patient_info, f, indent=2)
        
        self.update_dataset_info()
    
    def update_dataset_info(self):
        """Update dataset statistics"""
        dataset_info_path = "dataset/dataset_info.json"
        
        with open(dataset_info_path, 'r') as f:
            dataset_info = json.load(f)
        
        patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
        total_samples = 0
        
        for patient in patients:
            patient_info_file = f"dataset/patients/{patient}/info.json"
            if os.path.exists(patient_info_file):
                with open(patient_info_file, 'r') as f:
                    patient_info = json.load(f)
                total_samples += patient_info.get('total_samples', 0)
        
        dataset_info['total_patients'] = len(patients)
        dataset_info['total_samples'] = total_samples
        dataset_info['last_updated'] = datetime.now().isoformat()
        
        with open(dataset_info_path, 'w') as f:
            json.dump(dataset_info, f, indent=2)

if __name__ == "__main__":
    collector = DatasetCollector()
    
    # Example usage
    patient_id = collector.create_patient("Demo Patient")
    print(f"Created patient: {patient_id}")
    
    # Start data collection
    collector.collect_data(patient_id, samples_per_gesture=15)