"""
Main application for real-time face detection and finger counting.

Press Q in the webcam window to stop the program.
"""

import argparse

import cv2

from modules.face_detection import FaceDetector
from modules.hand_detection import HandDetector, run_synthetic_tests


def main(debug_mode=False):
    """Open one webcam and integrate face and hand detection."""
    face_detector = None
    hand_detector = None

    try:
        face_detector = FaceDetector()
        hand_detector = HandDetector()
    except (RuntimeError, OSError) as error:
        print(f"Error: {error}")
        if face_detector is not None:
            face_detector.close()
        if hand_detector is not None:
            hand_detector.close()
        return

    webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        print("Error: The webcam could not be opened.")
        print("Check that your webcam is connected and not used by another app.")
        webcam.release()
        face_detector.close()
        hand_detector.close()
        return

    print("Webcam opened successfully.")
    print("Press Q in the webcam window to quit.")

    try:
        while True:
            frame_captured, frame = webcam.read()

            if not frame_captured:
                print("Error: A webcam frame could not be captured.")
                break

            # Mirror the frame for natural left/right webcam viewing.
            frame = cv2.flip(frame, 1)

            # Both modules receive the same frame.
            timestamp_ms = int(
                cv2.getTickCount() * 1000 / cv2.getTickFrequency()
            )
            face_detector.detect_and_draw(frame, timestamp_ms)
            hand_detector.detect_and_draw(
                frame,
                timestamp_ms,
                debug_mode,
            )

            cv2.imshow(
                "Face Detection and Finger Counting System",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
    finally:
        webcam.release()
        face_detector.close()
        hand_detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show handedness and raw/smoothed finger counts.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run synthetic finger-count tests and exit.",
    )
    arguments = parser.parse_args()

    if arguments.test:
        run_synthetic_tests()
    else:
        main(debug_mode=arguments.debug)
