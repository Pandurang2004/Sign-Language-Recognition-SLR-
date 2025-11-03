import tensorflow as tf
import numpy as np
import os
import pickle
from config import MODEL_CONFIG, TRAINING_CONFIG, get_patient_gestures

class ModelTrainer:
    def __init__(self):
        self.model = None
    
    def create_model(self, num_gestures):
        """Create neural network model with dynamic output"""
        model = tf.keras.Sequential()
        
        # Input layer
        model.add(tf.keras.layers.Dense(
            MODEL_CONFIG["hidden_layers"][0],
            activation='relu',
            input_shape=(MODEL_CONFIG["input_shape"],)
        ))
        model.add(tf.keras.layers.Dropout(MODEL_CONFIG["dropout_rates"][0]))
        
        # Hidden layers
        for i in range(1, len(MODEL_CONFIG["hidden_layers"])):
            model.add(tf.keras.layers.Dense(
                MODEL_CONFIG["hidden_layers"][i],
                activation='relu'
            ))
            model.add(tf.keras.layers.Dropout(MODEL_CONFIG["dropout_rates"][i]))
        
        # Output layer - dynamic based on number of gestures
        model.add(tf.keras.layers.Dense(
            num_gestures,
            activation='softmax'
        ))
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=MODEL_CONFIG["learning_rate"]),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_patient_model(self, patient_id, training_data, training_labels):
        """Train model for specific patient"""
        gestures = get_patient_gestures(patient_id)
        num_gestures = len(gestures)
        
        if num_gestures == 0:
            print("❌ No gestures defined for this patient!")
            return None, None, None
        
        self.model = self.create_model(num_gestures)
        
        # Callbacks
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=TRAINING_CONFIG["early_stopping_patience"],
            restore_best_weights=True
        )
        
        # Train model
        history = self.model.fit(
            training_data, training_labels,
            epochs=TRAINING_CONFIG["epochs"],
            batch_size=TRAINING_CONFIG["batch_size"],
            validation_split=TRAINING_CONFIG["validation_split"],
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Save model
        model_path = f"dataset/patients/{patient_id}/model.h5"
        self.model.save(model_path)
        
        # Convert to TensorFlow Lite
        tflite_path = f"dataset/patients/{patient_id}/model.tflite"
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        tflite_model = converter.convert()
        
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        # Save gesture mapping
        gesture_config = {
            "gestures": gestures,
            "num_gestures": num_gestures,
            "model_info": {
                "input_shape": MODEL_CONFIG["input_shape"],
                "accuracy": history.history['accuracy'][-1]
            }
        }
        
        with open(f"dataset/patients/{patient_id}/model_config.json", 'w') as f:
            json.dump(gesture_config, f, indent=2)
        
        return history, model_path, tflite_path
    
    def load_patient_model(self, patient_id):
        """Load trained model for patient"""
        model_path = f"dataset/patients/{patient_id}/model.tflite"
        
        if os.path.exists(model_path):
            interpreter = tf.lite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            return interpreter
        return None