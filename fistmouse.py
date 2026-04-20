
"""
FistMouse: Control your mouse with your fist using computer vision.
---------------------------------------------------------------
This script uses OpenCV and a Haar cascade to detect a fist and moves the mouse pointer accordingly.
If the fist is close to the camera, it triggers a mouse click.

Configuration:
- Set the correct path to your Haar cascade XML for fist detection.
- Set your camera's focal length and screen size.
- Requires the 'mouse' and 'opencv-python' packages.
"""

import cv2
import mouse
from pathlib import Path
import time
import platform
import os

try:
    import mediapipe as mp
except ImportError:
    mp = None

HAS_MEDIAPIPE_HANDS = (
    mp is not None
    and hasattr(mp, "solutions")
    and hasattr(mp.solutions, "hands")
)

# --- CONFIGURATION ---
HAND_WIDTH = 10  # Real width of your fist in cm (approximate)
FOCAL_LENGTH = 500  # Set your camera's focal length in pixels (calibrate for accuracy)
CASCADE_PATH = "fist.xml"  # Path to your Haar cascade for fist detection
SCREEN_WIDTH = 1535  # Set to your screen width in pixels
SCREEN_HEIGHT = 863  # Set to your screen height in pixels
CAMERA_WIDTH = 640  # Prefer standard camera resolutions for better compatibility
CAMERA_HEIGHT = 480
MAX_FRAME_RETRIES = 15
CAMERA_INDEX_CANDIDATES = [0, 1, 2, 3]
DARK_FRAME_THRESHOLD = 4
DARK_FRAME_LIMIT = 20
CLICK_COOLDOWN_SECONDS = 0.45

BACKEND_NAMES = {
    getattr(cv2, "CAP_ANY", -1): "CAP_ANY",
    getattr(cv2, "CAP_DSHOW", -2): "CAP_DSHOW",
    getattr(cv2, "CAP_MSMF", -3): "CAP_MSMF",
}

def distance_finder(focal_length, real_width, width_in_frame):
    """Estimate distance from camera using similar triangles."""
    if width_in_frame == 0:
        return float('inf')
    return (real_width * focal_length) / width_in_frame

def running_in_wsl():
    """Detect WSL runtime where direct Linux webcam access is often unavailable."""
    if os.getenv("FM_ALLOW_WSL", "0") == "1":
        return False
    return platform.system() == "Linux" and "microsoft" in platform.release().lower()

def estimate_fist_closed(hand_landmarks):
    """Heuristic: closed fist has fingertips clustered close to wrist relative to hand size."""
    lm = hand_landmarks.landmark
    wrist = lm[0]
    middle_mcp = lm[9]
    hand_scale = ((middle_mcp.x - wrist.x) ** 2 + (middle_mcp.y - wrist.y) ** 2) ** 0.5
    hand_scale = max(hand_scale, 1e-6)

    tip_indices = [8, 12, 16, 20]
    tip_dist_sum = 0.0
    for idx in tip_indices:
        tip = lm[idx]
        tip_dist = ((tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2) ** 0.5
        tip_dist_sum += tip_dist / hand_scale

    mean_tip_ratio = tip_dist_sum / len(tip_indices)
    return mean_tip_ratio < 1.9

def validate_setup(cascade_path):
    """Fail fast with clear errors when required runtime resources are missing."""
    if running_in_wsl():
        raise RuntimeError(
            "Detected WSL runtime. Run this app with Windows Python instead of python3 in WSL. "
            "Example: powershell.exe -NoProfile -Command \"python 'C:\\...\\fistmouse.py'\""
        )

    fist_cascade = None
    use_mediapipe = HAS_MEDIAPIPE_HANDS
    if use_mediapipe:
        print("Using MediaPipe Hands for detection.")
    elif mp is not None:
        print("MediaPipe is installed, but this package build has no Hands solution API. Using cascade mode.")

    if not use_mediapipe:
        cascade_file = Path(cascade_path)
        if not cascade_file.is_file():
            fallback = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            print(
                f"Warning: Cascade file not found at '{cascade_path}'. "
                f"Using fallback cascade: '{fallback.name}'."
            )
            if not fallback.is_file():
                raise FileNotFoundError(
                    f"Cascade file not found: {cascade_path}. "
                    "Add the file to the project root or update CASCADE_PATH."
                )
            cascade_file = fallback

        fist_cascade = cv2.CascadeClassifier(str(cascade_file))
        if fist_cascade.empty():
            raise RuntimeError(
                f"Failed to load cascade from: {cascade_path}. "
                "Ensure the XML file is a valid Haar cascade."
            )

    # Try multiple OpenCV backends because MSMF can fail on some Windows camera drivers.
    backends = [cv2.CAP_ANY]
    if hasattr(cv2, "CAP_DSHOW"):
        backends.insert(0, cv2.CAP_DSHOW)
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(cv2.CAP_MSMF)

    cam = None
    selected = None
    for index in CAMERA_INDEX_CANDIDATES:
        for backend in backends:
            trial_cam = cv2.VideoCapture(index, backend)
            if not trial_cam.isOpened():
                trial_cam.release()
                continue

            # Validate that the stream can actually deliver frames before selecting it.
            ok_read = False
            for _ in range(8):
                ret, _ = trial_cam.read()
                if ret:
                    ok_read = True
                    break
                time.sleep(0.03)

            if ok_read:
                cam = trial_cam
                selected = (index, backend)
                break

            trial_cam.release()
        if cam is not None:
            break

    if cam is None:
        raise RuntimeError(
            "Could not open webcam (index 0). "
            "Close other camera apps and try again."
        )

    backend_name = BACKEND_NAMES.get(selected[1], str(selected[1]))
    print(f"Camera opened on index {selected[0]} with backend {backend_name}.")

    if hasattr(cv2, "CAP_PROP_FOURCC"):
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return fist_cascade, cam, use_mediapipe

fist_cascade = None
cam = None
hands = None

try:
    fist_cascade, cam, use_mediapipe = validate_setup(CASCADE_PATH)
    if use_mediapipe:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        mp_drawing = mp.solutions.drawing_utils
    time.sleep(0.25)
    minW = 0.1 * cam.get(3)
    minH = 0.1 * cam.get(4)
    failed_reads = 0
    dark_frames = 0
    fist_was_closed = False
    last_click_at = 0.0

    while True:
        ret, img = cam.read()
        if not ret:
            failed_reads += 1
            if failed_reads >= MAX_FRAME_RETRIES:
                print("Failed to grab frame from camera repeatedly. Exiting.")
                break
            time.sleep(0.03)
            continue
        failed_reads = 0

        brightness = cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[0]
        if brightness < DARK_FRAME_THRESHOLD:
            dark_frames += 1
        else:
            dark_frames = 0

        if dark_frames >= DARK_FRAME_LIMIT:
            cv2.putText(
                img,
                "Camera is returning dark frames. Check camera privacy shutter/permissions.",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        if use_mediapipe:
            frame_h, frame_w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            fist_closed = False
            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                palm = hand_landmarks.landmark[9]
                target_x = round(max(0, min(SCREEN_WIDTH - 1, palm.x * SCREEN_WIDTH)))
                target_y = round(max(0, min(SCREEN_HEIGHT - 1, palm.y * SCREEN_HEIGHT)))
                current_x, current_y = mouse.get_position()
                mouse.move(target_x - current_x, target_y - current_y, absolute=False, duration=0.08)

                fist_closed = estimate_fist_closed(hand_landmarks)
                status = "FIST" if fist_closed else "OPEN"
                color = (0, 0, 255) if fist_closed else (0, 255, 0)
                cv2.putText(img, f"Hand: {status}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

                now = time.time()
                if fist_closed and not fist_was_closed and (now - last_click_at) >= CLICK_COOLDOWN_SECONDS:
                    mouse.click()
                    last_click_at = now
            fist_was_closed = fist_closed
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            fists = fist_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(int(minW), int(minH)),
            )
            for (x, y, w, h) in fists:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                # Move mouse pointer to the detected fist position
                frame_h, frame_w = img.shape[:2]
                target_x = round((x / max(1, frame_w)) * SCREEN_WIDTH)
                target_y = round((y / max(1, frame_h)) * SCREEN_HEIGHT)
                current_x, current_y = mouse.get_position()
                mouse.move(target_x - current_x, target_y - current_y, absolute=False, duration=0.2)
                # Estimate distance and click if close
                distance = distance_finder(FOCAL_LENGTH, HAND_WIDTH, w)
                if distance < 40:
                    mouse.click()
        cv2.putText(
            img,
            f"Brightness: {brightness:.1f}",
            (10, img.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow('FistMouse Camera', img)
        k = cv2.waitKey(10) & 0xff
        if k == 27:  # ESC to exit
            break
except Exception as e:
    print(f"Error: {e}")
finally:
    if hands is not None:
        hands.close()
    if cam is not None:
        cam.release()
    cv2.destroyAllWindows()
