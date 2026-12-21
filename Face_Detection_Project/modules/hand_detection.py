"""MediaPipe hand detection and robust finger counting helpers."""

import math
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def distance_3d(first, second):
    """Return the Euclidean distance between two 3D landmarks."""
    return math.sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def finger_is_extended(landmarks, tip_index, dip_index, pip_index, mcp_index):
    """Check whether a long finger is extended using joint geometry."""
    tip = landmarks[tip_index]
    dip = landmarks[dip_index]
    pip = landmarks[pip_index]
    mcp = landmarks[mcp_index]

    direct_tip_mcp = distance_3d(tip, mcp)
    pip_mcp = distance_3d(pip, mcp)
    joint_path = (
        pip_mcp
        + distance_3d(pip, dip)
        + distance_3d(dip, tip)
    )

    if pip_mcp < 0.01 or joint_path < 0.01:
        return False

    straightness = direct_tip_mcp / joint_path
    tip_is_beyond_pip = direct_tip_mcp > pip_mcp * 1.25

    return straightness > 0.72 and tip_is_beyond_pip


def thumb_is_extended(landmarks, handedness_label):
    """Check whether the thumb is extended away from the palm."""
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]

    palm_points = (landmarks[5], landmarks[9], landmarks[13], landmarks[17])
    palm_center = SimpleNamespace(
        x=sum(point.x for point in palm_points) / 4,
        y=sum(point.y for point in palm_points) / 4,
        z=sum(point.z for point in palm_points) / 4,
    )

    tip_from_palm = distance_3d(thumb_tip, palm_center)
    ip_from_palm = distance_3d(thumb_ip, palm_center)
    mcp_from_palm = distance_3d(thumb_mcp, palm_center)

    tip_is_farther = (
        tip_from_palm > ip_from_palm * 1.10
        and tip_from_palm > mcp_from_palm * 1.08
    )

    if handedness_label == "Right":
        direction_is_extended = thumb_tip.x < thumb_ip.x
    else:
        direction_is_extended = thumb_tip.x > thumb_ip.x

    return tip_is_farther and direction_is_extended


def count_raised_fingers(landmarks, handedness_label):
    """Count raised fingers from 21 MediaPipe hand landmarks."""
    finger_count = 0

    finger_joint_indexes = (
        (8, 7, 6, 5),      # Index
        (12, 11, 10, 9),   # Middle
        (16, 15, 14, 13),  # Ring
        (20, 19, 18, 17),  # Pinky
    )

    for tip_index, dip_index, pip_index, mcp_index in finger_joint_indexes:
        if finger_is_extended(
            landmarks,
            tip_index,
            dip_index,
            pip_index,
            mcp_index,
        ):
            finger_count += 1

    if thumb_is_extended(landmarks, handedness_label):
        finger_count += 1

    return finger_count


class FingerCountSmoother:
    """Use a short majority vote to reduce unstable finger counts."""

    def __init__(self, history_length=5):
        self.history = deque(maxlen=history_length)
        self.last_stable_count = 0

    def update(self, raw_count):
        self.history.append(raw_count)

        if len(self.history) < 3:
            self.last_stable_count = raw_count
            return raw_count

        count_votes = Counter(self.history)
        most_common_count, vote_count = count_votes.most_common(1)[0]

        if vote_count >= 3:
            self.last_stable_count = most_common_count

        return self.last_stable_count


class HandDetector:
    """Load MediaPipe and detect hands, landmarks and finger counts."""

    def __init__(self):
        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "hand_landmarker.task"
        )

        if not model_path.is_file():
            raise RuntimeError(
                f"Hand Landmarker model was not found at: {model_path}"
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.detector = vision.HandLandmarker.create_from_options(options)
        self.smoothers = []

    def draw_landmarks(self, frame, landmarks):
        """Draw 21 hand points and their connections."""
        frame_height, frame_width, _ = frame.shape

        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            start = landmarks[connection.start]
            end = landmarks[connection.end]

            start_point = (
                int(start.x * frame_width),
                int(start.y * frame_height),
            )
            end_point = (
                int(end.x * frame_width),
                int(end.y * frame_height),
            )

            cv2.line(frame, start_point, end_point, (255, 0, 0), 2)

        for landmark in landmarks:
            point = (
                int(landmark.x * frame_width),
                int(landmark.y * frame_height),
            )
            cv2.circle(frame, point, 4, (0, 255, 255), -1)

    def detect_and_draw(self, frame, timestamp_ms, debug_mode=False):
        """Detect hands, draw landmarks, and return finger-count results."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        hand_results = []

        if len(self.smoothers) != len(result.hand_landmarks):
            self.smoothers = [
                FingerCountSmoother()
                for _ in result.hand_landmarks
            ]

        for hand_index, landmarks in enumerate(result.hand_landmarks):
            self.draw_landmarks(frame, landmarks)

            handedness = result.handedness[hand_index][0]
            handedness_label = handedness.category_name
            raw_count = count_raised_fingers(
                landmarks,
                handedness_label,
            )
            smoothed_count = self.smoothers[hand_index].update(raw_count)
            hand_results.append(
                (raw_count, smoothed_count, handedness_label)
            )

        self.draw_status(frame, hand_results, debug_mode)
        return hand_results

    def draw_status(self, frame, hand_results, debug_mode=False):
        """Display hand status and finger counts on the webcam frame."""
        if not hand_results:
            cv2.putText(
                frame,
                "Hand Not Detected",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return

        for hand_index, (raw_count, smoothed_count, handedness) in enumerate(
            hand_results
        ):
            if hand_index == 0:
                label = f"Fingers Raised: {smoothed_count}"
            else:
                label = (
                    f"Second Hand - Fingers Raised: {smoothed_count}"
                )

            cv2.putText(
                frame,
                label,
                (10, 65 + (hand_index * 35)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if debug_mode:
                debug_label = (
                    f"Hand: {handedness} | Raw: {raw_count} "
                    f"| Smoothed: {smoothed_count}"
                )
                cv2.putText(
                    frame,
                    debug_label,
                    (10, 135 + (hand_index * 70)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

    def close(self):
        """Release the MediaPipe Hand Landmarker."""
        self.detector.close()


def make_synthetic_landmarks(raised_fingers):
    """Create 21 landmarks for synthetic finger-count tests."""
    points = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    points[0] = SimpleNamespace(x=0.5, y=1.0, z=0.0)

    finger_mcp_x = (0.20, 0.35, 0.50, 0.65)
    finger_indexes = (8, 12, 16, 20)

    for finger_index, (tip_index, mcp_x) in enumerate(
        zip(finger_indexes, finger_mcp_x)
    ):
        mcp_index = (5, 9, 13, 17)[finger_index]
        pip_index = (6, 10, 14, 18)[finger_index]
        dip_index = (7, 11, 15, 19)[finger_index]

        points[mcp_index] = SimpleNamespace(x=mcp_x, y=0.70, z=0.0)
        points[pip_index] = SimpleNamespace(x=mcp_x, y=0.50, z=0.0)
        points[dip_index] = SimpleNamespace(x=mcp_x, y=0.30, z=0.0)
        points[tip_index] = SimpleNamespace(x=mcp_x, y=0.10, z=0.0)

        if tip_index not in raised_fingers:
            points[pip_index] = SimpleNamespace(x=mcp_x, y=0.50, z=0.0)
            points[dip_index] = SimpleNamespace(
                x=mcp_x + 0.05,
                y=0.40,
                z=0.0,
            )
            points[tip_index] = SimpleNamespace(
                x=mcp_x + 0.05,
                y=0.50,
                z=0.0,
            )

    points[2] = SimpleNamespace(x=0.42, y=0.75, z=0.0)
    points[3] = SimpleNamespace(x=0.40, y=0.70, z=0.0)
    points[4] = SimpleNamespace(x=0.42, y=0.68, z=0.0)

    return points


def run_synthetic_tests():
    """Verify 0-to-5 finger counts using synthetic landmarks."""
    test_cases = (
        ("Closed fist", (), 0),
        ("One finger", (8,), 1),
        ("Two fingers", (8, 12), 2),
        ("Three fingers", (8, 12, 16), 3),
        ("Four fingers", (8, 12, 16, 20), 4),
    )

    all_passed = True

    for gesture_name, raised_fingers, expected_count in test_cases:
        landmarks = make_synthetic_landmarks(raised_fingers)
        actual_count = count_raised_fingers(landmarks, "Right")
        passed = actual_count == expected_count
        print(
            f"{gesture_name}: expected {expected_count}, "
            f"actual {actual_count} - {'PASS' if passed else 'FAIL'}"
        )
        all_passed = all_passed and passed

    landmarks = make_synthetic_landmarks((8, 12, 16, 20))
    landmarks[2] = SimpleNamespace(x=0.45, y=0.75, z=0.0)
    landmarks[3] = SimpleNamespace(x=0.35, y=0.65, z=0.0)
    landmarks[4] = SimpleNamespace(x=0.25, y=0.55, z=0.0)
    actual_count = count_raised_fingers(landmarks, "Right")
    passed = actual_count == 5
    print(
        f"Five fingers: expected 5, actual {actual_count} "
        f"- {'PASS' if passed else 'FAIL'}"
    )
    all_passed = all_passed and passed

    if not all_passed:
        raise SystemExit("Synthetic finger-count tests failed.")
