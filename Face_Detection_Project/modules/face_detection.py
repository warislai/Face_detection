"""Reliable face detection using MediaPipe with an OpenCV fallback."""

from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class FaceDetector:
    """Detect faces with MediaPipe and fall back to OpenCV Haar Cascade."""

    def __init__(self):
        self.mp_detector = None
        self.haar_detector = None

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "blaze_face_short_range.tflite"
        )

        if model_path.is_file():
            try:
                base_options = mp_python.BaseOptions(
                    model_asset_path=str(model_path)
                )
                options = vision.FaceDetectorOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.VIDEO,
                    min_detection_confidence=0.45,
                    min_suppression_threshold=0.3,
                )
                self.mp_detector = (
                    vision.FaceDetector.create_from_options(options)
                )
            except (RuntimeError, OSError, ValueError):
                # Keep the Haar fallback available if MediaPipe cannot load.
                self.mp_detector = None

        # Haar Cascade is kept as a fallback if MediaPipe cannot initialize
        # or does not find a face in the current frame.
        cascade_path = (
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )
        self.haar_detector = cv2.CascadeClassifier(cascade_path)

        if self.haar_detector.empty():
            raise RuntimeError(
                "The OpenCV Haar Cascade face detector could not be loaded."
            )

    def _detect_with_mediapipe(self, frame, timestamp_ms):
        """Return pixel-coordinate face rectangles from MediaPipe."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )
        result = self.mp_detector.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        rectangles = []

        for detection in result.detections:
            if not detection.categories:
                continue

            confidence = detection.categories[0].score
            if confidence < 0.45:
                continue

            box = detection.bounding_box
            rectangles.append(
                (
                    int(box.origin_x),
                    int(box.origin_y),
                    int(box.width),
                    int(box.height),
                )
            )

        return rectangles

    def _detect_with_haar(self, frame):
        """Return face rectangles from the relaxed Haar fallback."""
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.haar_detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(20, 20),
        )

        return [
            (int(x), int(y), int(width), int(height))
            for (x, y, width, height) in faces
        ]

    def detect(self, frame, timestamp_ms):
        """Detect faces with MediaPipe, then use Haar when needed."""
        if self.mp_detector is not None:
            rectangles = self._detect_with_mediapipe(frame, timestamp_ms)
            if rectangles:
                return rectangles

        return self._detect_with_haar(frame)

    def draw_results(self, frame, detected_faces):
        """Draw green face rectangles and display face status."""
        for (x, y, width, height) in detected_faces:
            cv2.rectangle(
                frame,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2,
            )

        face_count = len(detected_faces)
        status = "Face Detected" if face_count > 0 else "Face Not Detected"
        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        return face_count

    def detect_and_draw(self, frame, timestamp_ms):
        """Detect faces, draw results, and return the face count."""
        detected_faces = self.detect(frame, timestamp_ms)
        return self.draw_results(frame, detected_faces)

    def close(self):
        """Release the MediaPipe face detector."""
        if self.mp_detector is not None:
            self.mp_detector.close()
