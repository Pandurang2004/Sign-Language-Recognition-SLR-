import cv2
import numpy as np
import mediapipe as mp
from config import DETECTION_CONFIG

class FeatureExtractor:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=DETECTION_CONFIG["min_detection_confidence"],
            min_tracking_confidence=DETECTION_CONFIG["min_tracking_confidence"]
        )
        self.mp_drawing = mp.solutions.drawing_utils
    
    def extract_landmarks(self, image):
        """Extract hand landmarks from image frame"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.hands.process(image_rgb)
        image_rgb.flags.writeable = True
        
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            features = self.landmarks_to_features(landmarks)
            return features, landmarks
        return None, None
    
    def landmarks_to_features(self, landmarks):
        """Convert landmarks to feature vector"""
        features = []
        for landmark in landmarks.landmark:
            features.extend([landmark.x, landmark.y, landmark.z])
        return np.array(features)
    
    def draw_landmarks(self, image, landmarks):
        """Draw hand landmarks on image"""
        self.mp_drawing.draw_landmarks(
            image, landmarks, self.mp_hands.HAND_CONNECTIONS
        )
        return image