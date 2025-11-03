import numpy as np
import tensorflow as tf
from config import DETECTION_CONFIG

class GestureRecognizer:
    def __init__(self, interpreter, gestures):
        self.interpreter = interpreter
        self.input_details = interpreter.get_input_details()
        self.output_details = interpreter.get_output_details()
        self.gestures = gestures
        self.prediction_history = []
    
    def predict(self, features):
        """Predict gesture from features"""
        if features is None or len(self.gestures) == 0:
            return None, 0.0
        
        # Prepare input
        input_data = np.array([features], dtype=np.float32)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get prediction
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        probabilities = output_data[0]
        
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        
        # Apply smoothing
        self.prediction_history.append(predicted_class)
        if len(self.prediction_history) > DETECTION_CONFIG["smoothing_window"]:
            self.prediction_history.pop(0)
        
        # Get stable prediction
        if len(self.prediction_history) == DETECTION_CONFIG["smoothing_window"]:
            stable_prediction = max(set(self.prediction_history), 
                                  key=self.prediction_history.count)
            confidence = probabilities[stable_prediction]
        else:
            stable_prediction = predicted_class
        
        if stable_prediction < len(self.gestures):
            gesture_name = self.gestures[stable_prediction]
        else:
            gesture_name = "Unknown"
        
        if confidence < DETECTION_CONFIG["min_confidence"]:
            return "Unknown", confidence
        
        return gesture_name, confidence