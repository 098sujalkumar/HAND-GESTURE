# Hand Gesture Detection Model

A real-time hand gesture detection system using your webcam. This application uses MediaPipe for hand tracking and OpenCV for camera access and display.

## Features

- Real-time hand detection and tracking
- Multiple gesture recognition:
  - 👍 Thumbs Up
  - ✌️ Peace Sign (Two fingers)
  - 👌 OK Sign
  - ✋ Open Hand (Five fingers)
  - Fist (Zero)
  - Point (One finger)
  - And more!
- Supports both left and right hands
- Visual feedback with hand landmarks and bounding boxes
- Mirror mode for natural interaction

## Requirements

- Python 3.7 or higher
- Webcam/camera
- Required Python packages (see requirements.txt)

## Installation

1. Install the required packages:
```bash
pip3 install -r requirements.txt
```

## Usage

Run the hand gesture detector:
```bash
python3 hand_gesture_detector.py
```

### Controls

- **Press 'q'** to quit the application
- Show your hand gestures to the camera
- The detected gesture will be displayed on screen

### Tips

- Make sure you have good lighting
- Keep your hand clearly visible in the camera frame
- Try different gestures and see what gets detected!
- The camera view is mirrored for easier interaction

## How It Works

1. The application captures video from your webcam
2. MediaPipe detects hands and extracts 21 hand landmarks
3. The gesture classifier analyzes finger positions based on landmark relationships
4. Detected gestures are displayed in real-time on the video feed

## Customization

You can modify the `detect_gesture()` method in `hand_gesture_detector.py` to:
- Add new gesture patterns
- Adjust gesture recognition thresholds
- Change the gesture detection logic

## Troubleshooting

- **Camera not opening**: Make sure no other application is using your camera
- **Low detection accuracy**: Improve lighting conditions and ensure your hand is fully visible
- **Import errors**: Make sure all dependencies are installed correctly

Enjoy detecting hand gestures! 🎉
