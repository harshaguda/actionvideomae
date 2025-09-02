import os
from typing import List

import cv2
import torch
import matplotlib.pyplot as plt
import numpy as np
import mediapipe as mp
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list

test_dir = "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = get_model_list()[0]

input_file = os.path.join(test_dir, "video_samples", "engagement", "engaged", "1_video1.mp4")

all_frames = []
# Create a row of 5 subplots
# fig, axes = plt.subplots(1, 5, figsize=(15, 3))
i = 0

from typing import List
import numpy as np
import mediapipe as mp
import cv2
import time
import warnings
warnings.filterwarnings("ignore")

def recognize_faces(frame: np.ndarray, device: str) -> List[np.array]:
    """
    Detects faces in the given image and returns the facial images cropped from the original.

    This function reads an image from the specified path, detects faces using the MediaPipe
    face detection model, and returns a list of cropped face images.

    Args:
        frame (numpy.ndarray): The image frame in which faces need to be detected.
        device (str): The device to run the face detection model on (not used with MediaPipe).

    Returns:
        list: A list of numpy arrays, representing a cropped face image from the original image.

    Example:
        faces = recognize_faces(image_frame, 'cpu')
        # faces contains the cropped face images detected in the frame.
    """
    mp_face_detection = mp.solutions.face_detection
    mp_drawing = mp.solutions.drawing_utils

    facial_images = []
    
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if len(frame.shape) == 3 and frame.shape[2] == 3 else frame
        results = face_detection.process(rgb_frame)
        
        if results.detections:
            h, w, _ = frame.shape
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)
                
                # Add some padding and ensure bounds are within image
                padding = 20
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(w, x2 + padding)
                y2 = min(h, y2 + padding)
                
                facial_images.append(frame[y1:y2, x1:x2, :])
    
    return facial_images

sliding_window_size = 20
fer = EmotiEffLibRecognizer(engine="onnx", model_name=model_name, device=device)
# Suppress MediaPipe logging
os.environ['GLOG_minloglevel'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# Read the whole video
cap = cv2.VideoCapture(4)
emo_text = "not available"
eng_text = "not available"
while cap.isOpened():
    success, image = cap.read()
    if not success:
        break
    start_time = time.time()
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    facial_images = recognize_faces(image_rgb, device)
    if len(facial_images) == 0:
        continue
    all_frames += facial_images
    print(f"Frame {i} processed in {time.time() - start_time:.2f} seconds, detected {len(facial_images)} faces")
    print("FPS :", 1.0 / (time.time() - start_time))
    # Draw each 10th frame
    
    print(len(all_frames))
    if len(all_frames) > sliding_window_size:
        # always keep all_frames size <= sliding_window_size
        # features = fer.extract_features(all_frames)
        # _, emotion_scores = fer.classify_emotions(features, logits=True)
        
        # emotion_score = np.mean(emotion_scores, axis=0)
        # emotion_idx = np.argmax(emotion_score)


        features = fer.extract_features(all_frames)
        _, emotion_scores = fer.classify_emotions(features, logits=True)
        _, engagement_scores = fer.classify_engagement(features, sliding_window_width=sliding_window_size)
        emotion_score = np.mean(emotion_scores, axis=0)
        engagement_score = np.mean(engagement_scores, axis=0)
        emotion_idx = np.argmax(emotion_score)
        engagement_idx = np.argmax(engagement_score)
        eng_text = fer.idx_to_engagement_class[engagement_idx]
        print(f"Predicted emotion: {fer.idx_to_emotion_class[emotion_idx]}, scores: {emotion_score}")
        # print(f"Predicted engagement: {fer.idx_to_engagement_class[engagement_idx]}, scores: {score}")
        # cv2.putText(image, f"Engagement: {fer.idx_to_engagement_class[engagement_idx]}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        all_frames = []
        emo_text = fer.idx_to_emotion_class[emotion_idx]
    # else:
    #     cv2.putText(image, "loading...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(image, f"Emotion: {emo_text}, {eng_text}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('faces', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    i += 1

cap.release()