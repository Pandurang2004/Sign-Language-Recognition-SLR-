import cv2
import numpy as np
from utils.feature_extractor import FeatureExtractor
from utils.gesture_recognizer import GestureRecognizer
from utils.model_trainer import ModelTrainer
from config import GESTURES

def run_demo(patient_id):
    """Run real-time gesture recognition demo"""
    print(f"Starting demo for patient: {patient_id}")
    
    # Load model
    trainer = ModelTrainer()
    interpreter = trainer.load_patient_model(patient_id)
    
    if interpreter is None:
        print("No trained model found! Train model first.")
        return
    
    recognizer = GestureRecognizer(interpreter)
    feature_extractor = FeatureExtractor()
    
    cap = cv2.VideoCapture(0)
    
    print("Demo started! Press 'Q' to quit.")
    print("Available gestures:", ", ".join(GESTURES))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        features, landmarks = feature_extractor.extract_landmarks(frame)
        
        if landmarks:
            feature_extractor.draw_landmarks(frame, landmarks)
            prediction, confidence = recognizer.predict(features)
            
            # Display prediction
            if prediction != "Unknown":
                color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
                cv2.putText(frame, f"{prediction.upper()} ({confidence:.2f})", 
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        else:
            cv2.putText(frame, "Show hand to camera", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('Sign Language Demo - Press Q to quit', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
    if patients:
        run_demo(patients[0])
    else:
        print("No patients found! Run collect_dataset.py first.")