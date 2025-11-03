import cv2
import numpy as np
import json
from utils.feature_extractor import FeatureExtractor
from utils.gesture_recognizer import GestureRecognizer
from utils.model_trainer import ModelTrainer
from config import get_patient_gestures, DETECTION_CONFIG

def run_demo(patient_id):
    """Run real-time gesture recognition demo"""
    gestures = get_patient_gestures(patient_id)
    
    if not gestures:
        print("❌ No gestures defined for this patient!")
        return
    
    print(f"Starting demo for patient: {patient_id}")
    print(f"🎯 Available gestures: {', '.join(gestures)}")
    
    # Load model
    trainer = ModelTrainer()
    interpreter = trainer.load_patient_model(patient_id)
    
    if interpreter is None:
        print("No trained model found! Train model first.")
        return
    
    recognizer = GestureRecognizer(interpreter, gestures)
    feature_extractor = FeatureExtractor()
    
    cap = cv2.VideoCapture(0)
    
    print("\n🚀 Demo started! Press 'Q' to quit.")
    print("📝 Make any of your trained gestures...")
    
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
            if prediction != "Unknown" and confidence >= DETECTION_CONFIG["min_confidence"]:
                color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
                cv2.putText(frame, f"{prediction.upper()}", (20, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.putText(frame, "Gesture not recognized", (20, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        else:
            cv2.putText(frame, "Show hand to camera", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display available gestures
        gesture_text = "Gestures: " + ", ".join(gestures)
        cv2.putText(frame, gesture_text, (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.imshow(f'SignLink Demo - {patient_id} - Press Q to quit', frame)
        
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