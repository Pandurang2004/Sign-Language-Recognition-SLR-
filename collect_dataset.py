import cv2
import numpy as np
import os
import json
from datetime import datetime
from utils.feature_extractor import FeatureExtractor
from config import save_patient_gestures, get_patient_gestures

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
                "description": "Parkinson's Sign Language Dataset - Dynamic Gestures"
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
        
        # Create patient info
        default_info = {
            "patient_id": patient_id,
            "name": patient_name,
            "created_date": datetime.now().isoformat(),
            "parkinsons_stage": "unknown",
            "samples_per_gesture": {},
            "total_samples": 0,
            "custom_gestures": []  # Track custom gestures
        }
        
        if patient_info:
            default_info.update(patient_info)
        
        with open(f"{patient_path}/info.json", 'w') as f:
            json.dump(default_info, f, indent=2)
        
        # Initialize empty gesture config
        save_patient_gestures(patient_id, [])
        
        self.update_dataset_info()
        return patient_id
    
    def manage_gestures(self, patient_id):
        """Let user add/remove gestures"""
        gestures = get_patient_gestures(patient_id)
        
        while True:
            print(f"\n📋 Current Gestures for Patient:")
            if not gestures:
                print("   No gestures defined yet")
            else:
                for i, gesture in enumerate(gestures, 1):
                    print(f"   {i}. {gesture}")
            
            print("\n🎯 Gesture Management:")
            print("   1. Add New Gesture")
            print("   2. Remove Gesture")
            print("   3. Start Data Collection")
            print("   4. Back to Main Menu")
            
            choice = input("\nChoose option (1-4): ").strip()
            
            if choice == '1':
                new_gesture = input("Enter new gesture name: ").strip().lower()
                if new_gesture and new_gesture not in gestures:
                    gestures.append(new_gesture)
                    save_patient_gestures(patient_id, gestures)
                    print(f"✅ Added gesture: {new_gesture}")
                    
                    # Create gesture folder
                    gesture_path = f"dataset/patients/{patient_id}/gestures/{new_gesture}"
                    os.makedirs(gesture_path, exist_ok=True)
                else:
                    print("❌ Gesture already exists or invalid name")
            
            elif choice == '2':
                if gestures:
                    print("\nSelect gesture to remove:")
                    for i, gesture in enumerate(gestures, 1):
                        print(f"   {i}. {gesture}")
                    try:
                        gesture_choice = int(input("Enter number: ")) - 1
                        if 0 <= gesture_choice < len(gestures):
                            removed_gesture = gestures.pop(gesture_choice)
                            save_patient_gestures(patient_id, gestures)
                            print(f"✅ Removed gesture: {removed_gesture}")
                        else:
                            print("❌ Invalid selection")
                    except ValueError:
                        print("❌ Please enter a valid number")
                else:
                    print("❌ No gestures to remove")
            
            elif choice == '3':
                if gestures:
                    return True  # Proceed to data collection
                else:
                    print("❌ Please add at least one gesture first")
            
            elif choice == '4':
                return False  # Go back to main menu
            
            else:
                print("❌ Invalid option")
    
    def collect_data(self, patient_id, samples_per_gesture=15):
        """Collect gesture data for patient"""
        gestures = get_patient_gestures(patient_id)
        
        if not gestures:
            print("❌ No gestures defined! Please add gestures first.")
            return
        
        patient_path = f"dataset/patients/{patient_id}"
        
        with open(f"{patient_path}/info.json", 'r') as f:
            patient_info = json.load(f)
        
        print(f"\n🎯 Collecting data for: {patient_info['name']}")
        print(f"📝 Gestures to train: {', '.join(gestures)}")
        print(f"📊 Samples per gesture: {samples_per_gesture}")
        
        cap = cv2.VideoCapture(0)
        
        for gesture_index, gesture in enumerate(gestures):
            print(f"\n--- Training: {gesture.upper()} ---")
            print("Instructions:")
            print("• Press SPACE to capture sample")
            print("• Press 'N' for next gesture") 
            print("• Press 'Q' to quit collection")
            print("• Make the same gesture consistently")
            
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
                cv2.putText(frame, "Press SPACE to capture", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, "Press N for next, Q to quit", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                if landmarks:
                    self.feature_extractor.draw_landmarks(frame, landmarks)
                    cv2.putText(frame, "Hand detected - Ready!", (10, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    cv2.putText(frame, "Show hand to camera", (10, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                cv2.imshow(f'Training: {gesture}', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' ') and features is not None:
                    sample_id = len(os.listdir(gesture_path)) + 1
                    np.save(f"{gesture_path}/sample_{sample_id:03d}.npy", features)
                    samples_collected += 1
                    print(f"  ✅ Sample {samples_collected} captured for '{gesture}'")
                
                elif key == ord('n'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
        
        cap.release()
        cv2.destroyAllWindows()
        self.update_patient_info(patient_id)
        print(f"\n🎉 Data collection completed for {patient_info['name']}!")
        print(f"📊 Trained {len(gestures)} gestures with {samples_per_gesture} samples each")
    
    def update_patient_info(self, patient_id):
        """Update patient sample counts"""
        gestures = get_patient_gestures(patient_id)
        patient_path = f"dataset/patients/{patient_id}"
        info_file = f"{patient_path}/info.json"
        
        with open(info_file, 'r') as f:
            patient_info = json.load(f)
        
        total_samples = 0
        samples_count = {}
        
        for gesture in gestures:
            gesture_path = f"{patient_path}/gestures/{gesture}"
            if os.path.exists(gesture_path):
                count = len([f for f in os.listdir(gesture_path) if f.endswith('.npy')])
                samples_count[gesture] = count
                total_samples += count
        
        patient_info['samples_per_gesture'] = samples_count
        patient_info['total_samples'] = total_samples
        patient_info['custom_gestures'] = gestures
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
    
    # Manage gestures and collect data
    if collector.manage_gestures(patient_id):
        collector.collect_data(patient_id, samples_per_gesture=10)