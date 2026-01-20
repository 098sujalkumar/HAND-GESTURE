import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import os
import urllib.request
import ssl

class HandGestureDetector:
    def __init__(self):
        # Download model file if it doesn't exist
        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            print("Downloading hand landmarker model...")
            print("This may take a moment...")
            model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            
            # Create SSL context that doesn't verify certificates (for macOS SSL issues)
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            
            try:
                # Try with SSL context
                req = urllib.request.Request(model_url)
                with urllib.request.urlopen(req, context=ssl_context) as response:
                    with open(model_path, 'wb') as out_file:
                        out_file.write(response.read())
                print("Model downloaded successfully!")
            except Exception as e:
                print(f"Error downloading model: {e}")
                print("\nPlease manually download the model:")
                print(f"1. Open this URL in your browser:")
                print(f"   {model_url}")
                print(f"2. Save the file as '{model_path}' in this directory:")
                print(f"   {os.getcwd()}")
                print("3. Run the script again")
                raise
        # Initialize MediaPipe hand landmarker with the new Tasks API
        # Disable GPU acceleration to avoid OpenGL issues on macOS
        base_options = python.BaseOptions(
            model_asset_path=model_path,
            delegate=python.BaseOptions.Delegate.CPU  # Force CPU mode
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options)
        
    def get_landmarks(self, image):
        """Extract hand landmarks from image"""
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Convert numpy array to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        # Detect hand landmarks
        detection_result = self.hand_landmarker.detect(mp_image)
        return detection_result
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)
    
    def fingers_up(self, landmarks, hand_side):
        """Determine which fingers are up with improved accuracy"""
        fingers = []
        
        # Thumb - check if extended (more accurate method)
        # Compare thumb tip to thumb IP joint and MCP joint
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        
        # Thumb is up if tip is above IP joint and extended outward
        if hand_side == "Right":
            # For right hand, thumb extends to the right (positive x)
            thumb_up = thumb_tip.x > thumb_ip.x and thumb_tip.y < thumb_mcp.y
        else:
            # For left hand, thumb extends to the left (negative x relative)
            thumb_up = thumb_tip.x < thumb_ip.x and thumb_tip.y < thumb_mcp.y
        
        fingers.append(thumb_up)
        
        # Other fingers - check if tip is above PIP and MCP joints
        finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
        finger_pips = [6, 10, 14, 18]  # PIP joints
        finger_mcps = [5, 9, 13, 17]   # MCP joints
        
        for tip, pip, mcp in zip(finger_tips, finger_pips, finger_mcps):
            # Finger is up if tip is above both PIP and MCP joints
            finger_up = landmarks[tip].y < landmarks[pip].y and landmarks[tip].y < landmarks[mcp].y
            fingers.append(finger_up)
        
        return fingers
    
    def detect_gesture(self, landmarks, hand_side):
        """Detect specific hand gestures based on finger positions"""
        fingers = self.fingers_up(landmarks, hand_side)
        
        # Count fingers up
        fingers_count = sum(fingers)
        
        # Get key points for gesture detection
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        index_mcp = landmarks[5]
        middle_mcp = landmarks[9]
        
        # Calculate distances for special gestures
        thumb_index_dist = self.calculate_distance(thumb_tip, index_tip)
        index_middle_dist = self.calculate_distance(index_tip, middle_tip)
        middle_ring_dist = self.calculate_distance(middle_tip, ring_tip)
        
        # Heart gesture: index and middle fingers together, thumb and pinky extended
        # Check if index and middle are close together and form a V
        if fingers == [1, 1, 1, 0, 0] and index_middle_dist < 0.05:
            # Check if thumb and pinky are extended outward
            thumb_pinky_dist = self.calculate_distance(thumb_tip, pinky_tip)
            if thumb_pinky_dist > 0.15:
                return "Heart ❤️"
        
        # Rock gesture: index and pinky up, middle and ring down
        if fingers == [0, 1, 0, 0, 1]:
            return "Rock 🤘"
        
        # ILY (I Love You) gesture: thumb, index, and pinky up
        if fingers == [1, 1, 0, 0, 1]:
            return "I Love You 🤟"
        
        # OK Sign: thumb and index form a circle
        if fingers == [1, 1, 0, 0, 0] and thumb_index_dist < 0.03:
            return "OK Sign 👌"
        
        # Thumbs Up: only thumb up
        if fingers == [1, 0, 0, 0, 0]:
            return "Thumbs Up 👍"
        
        # Point: only index up
        if fingers == [0, 1, 0, 0, 0]:
            return "Point / One 👆"
        
        # Peace: index and middle up
        if fingers == [0, 1, 1, 0, 0]:
            return "Peace / Two ✌️"
        
        # Three fingers
        if fingers == [0, 1, 1, 1, 0]:
            return "Three"
        
        # Four fingers
        if fingers == [0, 1, 1, 1, 1]:
            return "Four"
        
        # Open Hand: all fingers up
        if fingers == [0,1, 1, 1, 1, 1,0]:
            return "Open Hand / Five ✋"
        
        # Fist: no fingers up
        if fingers == [0, 0, 0, 0, 0]:
            return "Fist / Zero ✊"
        
        # Pinky Up
        if fingers == [0, 0, 0, 0, 1]:
            return "Pinky Up"
        
        # Victory (index and middle up, spread apart)
        if fingers == [0, 1, 1, 0, 0] and index_middle_dist > 0.08:
            return "Victory ✌️"
        
        # Default
        return f"Custom ({fingers_count} fingers)"
    
def main():
    # Initialize detector
    detector = HandGestureDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Hand Gesture Detection Started!")
    print("Press 'q' to quit")
    print("\nGestures you can try:")
    print("- Thumbs Up 👍")
    print("- Peace Sign ✌️")
    print("- OK Sign 👌")
    print("- Heart ❤️ (index & middle together, thumb & pinky out)")
    print("- Rock 🤘 (index & pinky up)")
    print("- I Love You 🤟 (thumb, index & pinky up)")
    print("- Victory ✌️ (index & middle spread)")
    print("- Open Hand ✋")
    print("- Fist ✊")
    print("- Point 👆")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Get hand landmarks from original frame (before flipping)
        detection_result = detector.get_landmarks(frame)
        
        # Flip frame horizontally for mirror effect (for display only)
        frame = cv2.flip(frame, 1)
        
        # Process each detected hand
        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                # Get hand side (Left/Right) - check handedness if available
                hand_side = "Unknown"
                if detection_result.handedness and idx < len(detection_result.handedness):
                    if detection_result.handedness[idx]:
                        # Flip the handedness label since we flipped the display
                        detected_side = detection_result.handedness[idx][0].display_name
                        # Reverse the label for correct display
                        hand_side = "Right" if detected_side == "Right" else "Left"
                
                # Detect gesture (use original landmarks, not flipped)
                gesture = detector.detect_gesture(hand_landmarks, hand_side)
                
                # Draw landmarks on flipped frame
                # Need to flip the landmark x coordinates for display
                h, w, c = frame.shape
                
                # Draw landmarks (flip x coordinate)
                for landmark in hand_landmarks:
                    x = int((1.0 - landmark.x) * w)  # Flip x coordinate
                    y = int(landmark.y * h)
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                
                # Draw connections on flipped frame
                connections = [
                    [0, 1], [1, 2], [2, 3], [3, 4],  # Thumb
                    [0, 5], [5, 6], [6, 7], [7, 8],  # Index
                    [0, 9], [9, 10], [10, 11], [11, 12],  # Middle
                    [0, 13], [13, 14], [14, 15], [15, 16],  # Ring
                    [0, 17], [17, 18], [18, 19], [19, 20],  # Pinky
                    [5, 9], [9, 13], [13, 17]  # Palm connections
                ]
                
                for connection in connections:
                    start_idx, end_idx = connection
                    if start_idx < len(hand_landmarks) and end_idx < len(hand_landmarks):
                        start = hand_landmarks[start_idx]
                        end = hand_landmarks[end_idx]
                        start_point = (int((1.0 - start.x) * w), int(start.y * h))  # Flip x
                        end_point = (int((1.0 - end.x) * w), int(end.y * h))  # Flip x
                        cv2.line(frame, start_point, end_point, (255, 0, 0), 2)
                
                # Get hand bounding box (using flipped x coordinates)
                x_coords = [(1.0 - lm.x) for lm in hand_landmarks]  # Flip x coordinates
                y_coords = [lm.y for lm in hand_landmarks]
                x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
                y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
                
                # Draw bounding box
                cv2.rectangle(frame, (x_min - 20, y_min - 20), 
                            (x_max + 20, y_max + 20), (0, 255, 0), 2)
                
                # Display gesture text
                cv2.putText(frame, f"{hand_side} Hand: {gesture}", 
                          (x_min - 20, y_min - 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Add instructions
        cv2.putText(frame, "Press 'q' to quit", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Hand Gesture Detection', frame)
        
        # Break on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nHand Gesture Detection Stopped!")

if __name__ == "__main__":
    main()
