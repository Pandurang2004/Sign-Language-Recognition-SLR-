import os
import sys
from collect_dataset import DatasetCollector
from train_model import train_patient_model
from demo import run_demo

def main():
    print("=" * 60)
    print("🏥 SIGNLINK - Dynamic Parkinson's Communication System")
    print("=" * 60)
    print("🌟 FEATURE: Create unlimited custom gestures!")
    
    collector = DatasetCollector()
    
    while True:
        print("\n📋 MAIN MENU:")
        print("1. Create New Patient")
        print("2. Manage Gestures & Collect Data")
        print("3. Train Model") 
        print("4. Run Live Demo")
        print("5. View Patient Info")
        print("6. Exit")
        
        choice = input("\nChoose option (1-6): ").strip()
        
        if choice == '1':
            patient_name = input("Enter patient name: ").strip()
            if patient_name:
                patient_id = collector.create_patient(patient_name)
                print(f"✅ Created patient: {patient_id}")
                print("💡 Next: Go to 'Manage Gestures' to add custom signs!")
        
        elif choice == '2':
            patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
            if patients:
                print("\nSelect patient:")
                for i, patient in enumerate(patients, 1):
                    print(f"  {i}. {patient}")
                try:
                    patient_choice = int(input("Enter number: ")) - 1
                    if 0 <= patient_choice < len(patients):
                        # First manage gestures, then collect data
                        if collector.manage_gestures(patients[patient_choice]):
                            samples = int(input("Samples per gesture (default 15): ") or "15")
                            collector.collect_data(patients[patient_choice], samples)
                    else:
                        print("❌ Invalid selection")
                except ValueError:
                    print("❌ Please enter a valid number")
            else:
                print("❌ No patients found. Create a patient first.")
        
        elif choice == '3':
            patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
            if patients:
                print("\nSelect patient to train:")
                for i, patient in enumerate(patients, 1):
                    print(f"  {i}. {patient}")
                try:
                    patient_choice = int(input("Enter number: ")) - 1
                    if 0 <= patient_choice < len(patients):
                        train_patient_model(patients[patient_choice])
                    else:
                        print("❌ Invalid selection")
                except ValueError:
                    print("❌ Please enter a valid number")
            else:
                print("❌ No patients found.")
        
        elif choice == '4':
            patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
            if patients:
                print("\nSelect patient for demo:")
                for i, patient in enumerate(patients, 1):
                    print(f"  {i}. {patient}")
                try:
                    patient_choice = int(input("Enter number: ")) - 1
                    if 0 <= patient_choice < len(patients):
                        run_demo(patients[patient_choice])
                    else:
                        print("❌ Invalid selection")
                except ValueError:
                    print("❌ Please enter a valid number")
            else:
                print("❌ No patients found.")
        
        elif choice == '5':
            patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
            if patients:
                print("\nPatient Information:")
                for patient in patients:
                    info_file = f"dataset/patients/{patient}/info.json"
                    if os.path.exists(info_file):
                        with open(info_file, 'r') as f:
                            info = json.load(f)
                        print(f"\n👤 {info['name']} ({patient})")
                        print(f"   📊 Total samples: {info.get('total_samples', 0)}")
                        gestures = info.get('custom_gestures', [])
                        print(f"   🎯 Gestures: {', '.join(gestures) if gestures else 'None'}")
            else:
                print("❌ No patients found.")
        
        elif choice == '6':
            print("👋 Thank you for using SignLink!")
            break
        
        else:
            print("❌ Invalid option")

if __name__ == "__main__":
    main()