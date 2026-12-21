# Real-Time Face Detection and Finger Counting

A beginner-friendly Python project that detects a face and raised fingers in
the same webcam window. It combines MediaPipe BlazeFace, OpenCV Haar Cascade
fallback, and MediaPipe Hand Landmarker.

## Project Folder Structure

```text
Face_Detection_Project/
|- main.py                 # Webcam loop and module integration
|- requirements.txt        # Compatible Python dependencies
|- README.md               # Project documentation
|- modules/
|  |- __init__.py          # Marks modules as a Python package
|  |- face_detection.py    # MediaPipe face detection + Haar fallback
|  |- hand_detection.py    # MediaPipe hand and finger detection
|- models/
|  |- hand_landmarker.task       # MediaPipe hand model
|  |- blaze_face_short_range.tflite # MediaPipe face model
|- images/                 # Reserved for future image testing
```

The face detector uses MediaPipe's short-range BlazeFace model. OpenCV's
built-in Haar Cascade remains as a fallback. The MediaPipe
`hand_landmarker.task` file is required for hand detection.

## Python File Responsibilities

### `main.py`

`main.py` is the application entry point. It opens the webcam once, mirrors
each frame, uses one timestamp for both MediaPipe detectors, sends the same
frame to both detection modules, displays the combined result, handles `Q`,
and releases resources.

### `modules/face_detection.py`

This module contains the reusable `FaceDetector` class. It loads MediaPipe
BlazeFace, detects faces, draws green rectangles, shows `Face Detected` or
`Face Not Detected`, and returns the face count. If MediaPipe does not find a
face, the module uses a relaxed OpenCV Haar Cascade fallback.

### `modules/hand_detection.py`

This module contains the reusable `HandDetector` class and finger-counting
helpers. It loads MediaPipe Hand Landmarker, detects up to two hands, draws
21 landmarks and connections, counts fingers, applies temporal smoothing,
and displays `Hand Not Detected` when needed.

### `modules/__init__.py`

This empty package initializer lets `main.py` import the modules using
`modules.face_detection` and `modules.hand_detection`.

## Required Software

- Windows, macOS, or Linux
- Python 3.10 or newer
- A webcam
- VS Code or another Python editor
- Internet access during installation

### Python and MediaPipe Compatibility

The pinned MediaPipe 1.5.0 release used by this project supports Python 3.14.
The requirements keep both OpenCV packages on the compatible 4.x release.
Older MediaPipe releases commonly supported Python 3.9 through 3.13.

If your Python version is older than 3.10, install Python 3.10 or newer.
If `pip` cannot install MediaPipe, create a virtual environment using a
supported Python version and install the requirements again.

## Installation

1. Open `Face_Detection_Project` in VS Code.
2. Open the VS Code terminal in the project folder.
3. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

4. Activate it:

   - Windows PowerShell:

     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```

   - Windows Command Prompt:

     ```bat
     .venv\Scripts\activate.bat
     ```

   - macOS or Linux:

     ```bash
     source .venv/bin/activate
     ```

5. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

## Run the Project

```powershell
python main.py
```

The window title is **Face Detection and Finger Counting System**.

## How Finger Counting Works

MediaPipe finds 21 landmarks on each detected hand:

- For index, middle, ring and pinky, the code compares the tip, DIP, PIP and
  MCP landmarks.
- A finger is extended only when its MCP-to-tip distance is sufficiently long
  and its joint path is nearly straight.
- Curled fingers are rejected by checking the straightness and the tip's
  distance beyond the PIP joint.
- The thumb compares its tip, IP, MCP and a palm reference point.
- The thumb also uses MediaPipe's left/right handedness label to validate its
  direction.
- A five-frame majority vote smooths the count and reduces flickering.
- The final count is from 0 to 5.

The webcam display is mirrored. MediaPipe's handedness result and the thumb
direction check are applied to that mirrored frame, so left/right orientation
matches the displayed hand.

The program supports up to two hands. The first hand shows:

```text
Fingers Raised: 3
```

A second hand shows:

```text
Second Hand - Fingers Raised: 2
```

## How Face Detection Works

`modules/face_detection.py` sends the RGB frame to MediaPipe BlazeFace using
a VIDEO timestamp. A lower confidence threshold supports visible faces with
moderate rotation and lighting changes. If MediaPipe finds no face, the module
uses the OpenCV Haar Cascade fallback with relaxed parameters. Detected face
rectangles are drawn in green. The module returns the face count and displays
`Face Detected` or `Face Not Detected`.

## Testing

1. Run `python main.py`.
2. Allow webcam permission if prompted.
3. Place your face and one hand in front of the webcam.
4. The same window should show:
   - A green face rectangle
   - Blue hand connections and yellow landmarks
   - `Face Detected`
   - `Fingers Raised: X`
5. Raise 1, 2, 3, 4, and 5 fingers separately.
6. Keep your palm facing the camera and hold each gesture for a moment.
7. Move your hand away to test `Hand Not Detected`.
8. Move your face away to test `Face Not Detected`.

The face and hand results appear in the same window because `main.py` passes
the same mirrored frame to `FaceDetector.detect_and_draw()` and
`HandDetector.detect_and_draw()`.

For accurate thumb counting, keep the thumb clearly separated from the
fingers and face the palm toward the webcam.

## Synthetic Finger Tests

Run the built-in synthetic tests without opening the webcam:

```powershell
python main.py --test
```

This verifies closed fist, one, two, three, four and five finger landmark
configurations. Synthetic tests verify the helper logic only; they cannot
guarantee perfect real-world webcam recognition.

## Debugging Option

Run:

```powershell
python main.py --debug
```

The debug display adds MediaPipe handedness, current raw count and smoothed
count. Hand landmarks are drawn on the same webcam frame. The normal
`Fingers Raised: X` display remains visible.

## Stop the Program

Click the webcam window and press **Q**. The program releases the webcam,
closes the MediaPipe detector, and closes all OpenCV windows.

## Common Errors

### `ModuleNotFoundError: No module named 'cv2'`

Install dependencies in the active virtual environment:

```powershell
python -m pip install -r requirements.txt
```

### `ModuleNotFoundError: No module named 'mediapipe'`

Install the requirements again:

```powershell
python -m pip install -r requirements.txt
```

### `Hand Landmarker model was not found`

Make sure `models\hand_landmarker.task` exists. If it is missing, download the
official MediaPipe model into that exact path.

### `Face detector model was not found`

The program can still use the Haar fallback, but MediaPipe face detection will
not be available. Confirm that `models\blaze_face_short_range.tflite` exists
for the recommended detector.

### `Error: The webcam could not be opened`

- Close Zoom, Teams, or another application using the webcam.
- Allow camera permission in operating system settings.
- Confirm that the webcam is connected.
- If there are multiple cameras, change `cv2.VideoCapture(0)` to
  `cv2.VideoCapture(1)` in `main.py`.

### Finger count is incorrect

- Face the palm toward the camera.
- Keep fingers separated and hold the gesture steady.
- Move your hand closer to the camera.
- Improve lighting and remove objects in front of the hand.
- Run `python main.py --debug` to inspect handedness and raw/smoothed counts.
- A rapid transition can temporarily show a previous stable count while the
  majority-vote history fills.

### `ModuleNotFoundError: No module named 'modules'`

Run `main.py` from the project folder so Python can find the `modules`
package:

```powershell
cd D:\Face_Detection\Face_Detection_Project
python main.py
```

### `ModuleNotFoundError: No module named 'modules.face_detection'`

Confirm that `modules\__init__.py`, `modules\face_detection.py`, and
`modules\hand_detection.py` exist. Do not rename the `modules` folder.
