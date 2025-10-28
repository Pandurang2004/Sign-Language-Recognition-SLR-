import os
import sys
from collect_dataset import DatasetCollector
from train_model import train_patient_model
from demo import run_demo

def main():
    print("=" * 50)
    print("🏥 SIGNLINK - Parkinson's Communication System")
    print("=" * 50)
    
    collector = DatasetCollector()
    
    while True:
        print("\n📋 MAIN MENU:")
        print("1. Create New Patient")
        print("2. Collect Training Data")
        print("3. Train Model")
        print("4. Run Demo")
        print("5. Exit")
        
        choice = input("\nChoose option (1-5): ").strip()
        
        if choice == '1':
            patient_name = input("Enter patient name: ").strip()
            if patient_name:
                patient_id = collector.create_patient(patient_name)
                print(f"✅ Created patient: {patient_id}")
        
        elif choice == '2':
            patients = [p for p in os.listdir("dataset/patients") if p.startswith('patient_')]
            if patients:
                print("\nSelect patient:")
                for i, patient in enumerate(patients, 1):
                    print(f"  {i}. {patient}")
                try:
                    patient_choice = int(input("Enter number: ")) - 1
                    if 0 <= patient_choice < len(patients):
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
            print("👋 Thank you for using SignLink!")
            break
        
        else:
            print("❌ Invalid option")

if __name__ == "__main__":
    main()