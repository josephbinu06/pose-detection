import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from ultralytics import YOLO

# Initialize YOLOv11 model
print("Loading YOLO model...")
model = YOLO('yolo11n.pt')

# Create PoseLandmarker with IMAGE mode
print("Initializing MediaPipe Pose...")
base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False,
    running_mode=vision.RunningMode.IMAGE  # Changed to IMAGE mode
)
detector = vision.PoseLandmarker.create_from_options(options)

# Pose connections for drawing skeleton
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),  # Face
    (0, 4), (4, 5), (5, 6), (6, 8),  # Face
    (9, 10),  # Mouth
    (11, 12),  # Shoulders
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),  # Left arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),  # Right arm
    (11, 23), (12, 24), (23, 24),  # Torso
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),  # Left leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)   # Right leg
]

def draw_skeleton(image, landmarks):
    """Draw skeleton on the image"""
    h, w = image.shape[:2]
    
    # Draw connections
    for connection in POSE_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            start_point = landmarks[start_idx]
            end_point = landmarks[end_idx]
            
            start_x = int(start_point.x * w)
            start_y = int(start_point.y * h)
            end_x = int(end_point.x * w)
            end_y = int(end_point.y * h)
            
            # Draw line (green)
            cv2.line(image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
    
    # Draw landmarks (red dots)
    for landmark in landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(image, (x, y), 4, (0, 0, 255), -1)
    
    return image

# Initialize webcam
cap = cv2.VideoCapture(0)

print("Starting pose detection...")
print("Press 'q' to quit")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to read from camera")
        break
    
    # Flip frame horizontally for mirror view
    frame = cv2.flip(frame, 1)
    
    # Run YOLOv11 detection - only detect persons (class 0)
    results = model(frame, classes=[0], verbose=False)
    
    # Process each detected person
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Add some padding
            padding = 20
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(frame.shape[1], x2 + padding)
            y2 = min(frame.shape[0], y2 + padding)
            
            # Extract person region
            person_roi = frame[y1:y2, x1:x2].copy()
            
            if person_roi.size == 0:
                continue
            
            # Convert BGR to RGB for MediaPipe
            person_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
            
            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=person_rgb)
            
            # Detect pose (using IMAGE mode, no timestamp needed)
            detection_result = detector.detect(mp_image)
            
            if detection_result.pose_landmarks:
                # Get the first person's landmarks
                landmarks = detection_result.pose_landmarks[0]
                
                # Draw skeleton on the ROI
                person_roi = draw_skeleton(person_roi, landmarks)
                
                # Replace the ROI in the original frame
                frame[y1:y2, x1:x2] = person_roi
    
    # Display the frame
    cv2.imshow('Pose Detection - YOLOv11 + MediaPipe', frame)
    
    # Break loop on 'q' press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
detector.close()