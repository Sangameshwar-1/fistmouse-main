"""
FistMouse: Control your mouse with your hand using computer vision.
"""

import os
import platform
import time
from pathlib import Path

import cv2
import mouse

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    import keyboard
except ImportError:
    keyboard = None

HAS_MEDIAPIPE_HANDS = (
    mp is not None
    and hasattr(mp, "solutions")
    and hasattr(mp.solutions, "hands")
)

# --- CONFIGURATION ---
HAND_WIDTH = 10
FOCAL_LENGTH = 500
CASCADE_PATH = "fist.xml"
SCREEN_WIDTH = 1535
SCREEN_HEIGHT = 863
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
MAX_FRAME_RETRIES = 15
CAMERA_INDEX_CANDIDATES = [0, 1, 2, 3]
DARK_FRAME_THRESHOLD = 4
DARK_FRAME_LIMIT = 20

# Gesture tuning
PINCH_CLOSE_THRESHOLD = 0.33
PINCH_OPEN_THRESHOLD = 0.45
DRAG_HOLD_SECONDS = 0.33
TAP_MAX_DURATION_SECONDS = 0.24
TAP_MOVE_TOLERANCE_PX = 36

# Depth-click tuning
DEPTH_SMOOTHING_ALPHA = 0.2
DEPTH_CLICK_COOLDOWN_SECONDS = 0.35
DEPTH_CLICK_DELTA_MIN_CM = 1.0
DEPTH_DOUBLE_CLICK_DELTA_MIN_CM = 1.5
DEPTH_CLICK_DELTA_MAX_CM = 4.0

# Stability tuning
CURSOR_SMOOTHING_ALPHA = 0.22
CURSOR_DEADZONE_PX = 10

# Multi-finger pinch window gestures
MULTI_PINCH_DISTANCE_THRESHOLD = 0.42
WINDOW_GESTURE_FRAMES_REQUIRED = 2
WINDOW_GESTURE_COOLDOWN_SECONDS = 1.2
CLOSE_ALL_ALT_F4_COUNT = 8

BACKEND_NAMES = {
    getattr(cv2, "CAP_ANY", -1): "CAP_ANY",
    getattr(cv2, "CAP_DSHOW", -2): "CAP_DSHOW",
    getattr(cv2, "CAP_MSMF", -3): "CAP_MSMF",
}


def distance_finder(focal_length, real_width, width_in_frame):
    if width_in_frame == 0:
        return float("inf")
    return (real_width * focal_length) / width_in_frame


def running_in_wsl():
    if os.getenv("FM_ALLOW_WSL", "0") == "1":
        return False
    return platform.system() == "Linux" and "microsoft" in platform.release().lower()


def classify_hand_pose(hand_landmarks):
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

    extended_count = 0
    finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    for tip_idx, pip_idx in finger_pairs:
        if lm[tip_idx].y < lm[pip_idx].y:
            extended_count += 1

    index_extended = lm[8].y < lm[6].y

    if extended_count == 1 and index_extended:
        return "SINGLE_FINGER"
    if mean_tip_ratio < 1.55 and extended_count <= 1:
        return "FIST"
    if mean_tip_ratio > 2.05 and extended_count >= 3:
        return "PALM"
    return "FINGERS"


def draw_fist_fingertip_markers(img, hand_landmarks):
    frame_h, frame_w = img.shape[:2]
    fingertip_ids = [4, 8, 12, 16, 20]
    for idx in fingertip_ids:
        tip = hand_landmarks.landmark[idx]
        px = int(max(0, min(frame_w - 1, tip.x * frame_w)))
        py = int(max(0, min(frame_h - 1, tip.y * frame_h)))
        cv2.circle(img, (px, py), 8, (0, 0, 255), 2)
        cv2.circle(img, (px, py), 3, (255, 255, 255), -1)


def draw_finger_name_labels(img, hand_landmarks):
    frame_h, frame_w = img.shape[:2]
    finger_tips = {
        "Thumb": 4,
        "Index": 8,
        "Middle": 12,
        "Ring": 16,
        "Pinky": 20,
    }
    for name, idx in finger_tips.items():
        tip = hand_landmarks.landmark[idx]
        px = int(max(0, min(frame_w - 1, tip.x * frame_w)))
        py = int(max(0, min(frame_h - 1, tip.y * frame_h)))
        cv2.circle(img, (px, py), 4, (255, 255, 0), -1)
        cv2.putText(
            img,
            name,
            (px + 8, py - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )


def _thumb_tip_distance_ratio(lm, tip_idx, hand_scale):
    thumb_tip = lm[4]
    tip = lm[tip_idx]
    dist = ((thumb_tip.x - tip.x) ** 2 + (thumb_tip.y - tip.y) ** 2) ** 0.5
    return dist / hand_scale


def detect_three_finger_pinch(lm, hand_scale):
    idx_close = _thumb_tip_distance_ratio(lm, 8, hand_scale) < MULTI_PINCH_DISTANCE_THRESHOLD
    mid_close = _thumb_tip_distance_ratio(lm, 12, hand_scale) < MULTI_PINCH_DISTANCE_THRESHOLD
    ring_far = _thumb_tip_distance_ratio(lm, 16, hand_scale) > (MULTI_PINCH_DISTANCE_THRESHOLD + 0.08)
    pinky_far = _thumb_tip_distance_ratio(lm, 20, hand_scale) > (MULTI_PINCH_DISTANCE_THRESHOLD + 0.08)
    return idx_close and mid_close and ring_far and pinky_far


def detect_five_finger_pinch(lm, hand_scale):
    tip_ids = [4, 8, 12, 16, 20]
    coords = [(lm[i].x, lm[i].y) for i in tip_ids]
    cx = sum(p[0] for p in coords) / len(coords)
    cy = sum(p[1] for p in coords) / len(coords)
    cluster = 0.0
    for x, y in coords:
        cluster += ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
    mean_cluster = (cluster / len(coords)) / hand_scale
    return mean_cluster < (MULTI_PINCH_DISTANCE_THRESHOLD * 0.85)


def trigger_close_current_window():
    if keyboard is None:
        return False
    keyboard.send("alt+f4")
    return True


def trigger_close_all_windows():
    if keyboard is None:
        return False
    for _ in range(CLOSE_ALL_ALT_F4_COUNT):
        keyboard.send("alt+f4")
        time.sleep(0.06)
    return True


def perform_double_click():
    mouse.click()
    time.sleep(0.05)
    mouse.click()


def validate_setup(cascade_path):
    if running_in_wsl():
        raise RuntimeError(
            "Detected WSL runtime. Run this app with Windows Python instead of python3 in WSL. "
            "Example: powershell.exe -NoProfile -Command \"python 'C:\\\\...\\fistmouse.py'\""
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
            raise FileNotFoundError(
                f"Cascade file not found: {cascade_path}. "
                "Add a fist-specific cascade file to the project root or install a MediaPipe build with Hands support."
            )
        fist_cascade = cv2.CascadeClassifier(str(cascade_file))
        if fist_cascade.empty():
            raise RuntimeError(
                f"Failed to load cascade from: {cascade_path}. Ensure the XML file is a valid Haar cascade."
            )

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
        raise RuntimeError("Could not open webcam (index 0). Close other camera apps and try again.")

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

    pinch_active = False
    pinch_started_at = 0.0
    pinch_start_pointer = (0, 0)
    drag_active = False

    smoothed_depth_cm = None
    previous_depth_cm = None
    previous_depth_at = 0.0
    last_depth_click_at = 0.0

    smoothed_target_x = None
    smoothed_target_y = None

    three_finger_streak = 0
    five_finger_streak = 0
    last_window_gesture_at = 0.0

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
            now = time.time()

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                draw_finger_name_labels(img, hand_landmarks)

                lm = hand_landmarks.landmark
                wrist = lm[0]
                middle_mcp = lm[9]
                index_tip = lm[8]
                thumb_tip = lm[4]

                hand_scale = ((middle_mcp.x - wrist.x) ** 2 + (middle_mcp.y - wrist.y) ** 2) ** 0.5
                hand_scale = max(hand_scale, 1e-6)

                pinch_dist = ((index_tip.x - thumb_tip.x) ** 2 + (index_tip.y - thumb_tip.y) ** 2) ** 0.5
                pinch_ratio = pinch_dist / hand_scale

                hand_pose = classify_hand_pose(hand_landmarks)

                # Reverse left-right mapping by mirroring x across screen width.
                target_x = round(max(0, min(SCREEN_WIDTH - 1, (1.0 - index_tip.x) * SCREEN_WIDTH)))
                target_y = round(max(0, min(SCREEN_HEIGHT - 1, index_tip.y * SCREEN_HEIGHT)))

                if smoothed_target_x is None:
                    smoothed_target_x = float(target_x)
                    smoothed_target_y = float(target_y)
                else:
                    smoothed_target_x = (
                        CURSOR_SMOOTHING_ALPHA * target_x
                        + (1.0 - CURSOR_SMOOTHING_ALPHA) * smoothed_target_x
                    )
                    smoothed_target_y = (
                        CURSOR_SMOOTHING_ALPHA * target_y
                        + (1.0 - CURSOR_SMOOTHING_ALPHA) * smoothed_target_y
                    )

                if hand_pose == "SINGLE_FINGER":
                    current_x, current_y = mouse.get_position()
                    move_dx = int(round(smoothed_target_x)) - current_x
                    move_dy = int(round(smoothed_target_y)) - current_y
                    if (move_dx * move_dx + move_dy * move_dy) ** 0.5 >= CURSOR_DEADZONE_PX:
                        mouse.move(move_dx, move_dy, absolute=False, duration=0.08)

                depth_cm = max(0.0, -index_tip.z * 100.0)
                if smoothed_depth_cm is None:
                    smoothed_depth_cm = depth_cm
                else:
                    smoothed_depth_cm = (
                        DEPTH_SMOOTHING_ALPHA * depth_cm
                        + (1.0 - DEPTH_SMOOTHING_ALPHA) * smoothed_depth_cm
                    )

                if previous_depth_cm is not None and previous_depth_at > 0:
                    dt = max(1e-3, now - previous_depth_at)
                    depth_delta_cm = smoothed_depth_cm - previous_depth_cm
                    depth_velocity_cm_s = depth_delta_cm / dt
                else:
                    depth_delta_cm = 0.0
                    depth_velocity_cm_s = 0.0
                previous_depth_cm = smoothed_depth_cm
                previous_depth_at = now

                if hand_pose == "FIST":
                    pose_color = (0, 0, 255)
                    draw_fist_fingertip_markers(img, hand_landmarks)
                elif hand_pose == "SINGLE_FINGER":
                    pose_color = (0, 255, 255)
                    tip_px = int(max(0, min(frame_w - 1, index_tip.x * frame_w)))
                    tip_py = int(max(0, min(frame_h - 1, index_tip.y * frame_h)))
                    cv2.circle(img, (tip_px, tip_py), 10, (0, 255, 255), 2)
                    cv2.putText(img, "INDEX", (tip_px + 10, tip_py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
                elif hand_pose == "PALM":
                    pose_color = (0, 255, 0)
                else:
                    pose_color = (255, 200, 0)

                cv2.putText(img, f"Pose: {hand_pose}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, pose_color, 2, cv2.LINE_AA)
                cv2.putText(img, f"Depth(index): {smoothed_depth_cm:.1f} cm", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA)
                cv2.putText(img, f"Pinch ratio: {pinch_ratio:.2f}", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, f"Depth vel: {depth_velocity_cm_s:+.1f} cm/s", (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1, cv2.LINE_AA)
                cv2.putText(img, f"Depth d: {abs(depth_delta_cm):.2f} cm", (10, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)

                depth_click_candidate = (
                    hand_pose == "SINGLE_FINGER"
                    and not drag_active
                    and abs(depth_delta_cm) >= DEPTH_CLICK_DELTA_MIN_CM
                    and abs(depth_delta_cm) <= DEPTH_CLICK_DELTA_MAX_CM
                )
                if depth_click_candidate and (now - last_depth_click_at) >= DEPTH_CLICK_COOLDOWN_SECONDS:
                    if abs(depth_delta_cm) >= DEPTH_DOUBLE_CLICK_DELTA_MIN_CM:
                        perform_double_click()
                        cv2.putText(img, "Gesture: DEPTH DOUBLE CLICK", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2, cv2.LINE_AA)
                    else:
                        mouse.click()
                        cv2.putText(img, "Gesture: DEPTH CLICK", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2, cv2.LINE_AA)
                    last_depth_click_at = now

                # New window control gestures.
                three_finger_candidate = detect_three_finger_pinch(lm, hand_scale)
                five_finger_candidate = detect_five_finger_pinch(lm, hand_scale)
                if five_finger_candidate:
                    five_finger_streak += 1
                else:
                    five_finger_streak = 0
                if three_finger_candidate and not five_finger_candidate:
                    three_finger_streak += 1
                else:
                    three_finger_streak = 0

                if (now - last_window_gesture_at) >= WINDOW_GESTURE_COOLDOWN_SECONDS:
                    if five_finger_streak >= WINDOW_GESTURE_FRAMES_REQUIRED:
                        if trigger_close_all_windows():
                            cv2.putText(img, "Gesture: CLOSE ALL WINDOWS", (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2, cv2.LINE_AA)
                        else:
                            cv2.putText(img, "Install 'keyboard' for window gestures", (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 150, 255), 1, cv2.LINE_AA)
                        last_window_gesture_at = now
                        five_finger_streak = 0
                        three_finger_streak = 0
                    elif three_finger_streak >= WINDOW_GESTURE_FRAMES_REQUIRED:
                        if trigger_close_current_window():
                            cv2.putText(img, "Gesture: CLOSE WINDOW", (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2, cv2.LINE_AA)
                        else:
                            cv2.putText(img, "Install 'keyboard' for window gestures", (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 150, 255), 1, cv2.LINE_AA)
                        last_window_gesture_at = now
                        five_finger_streak = 0
                        three_finger_streak = 0

                if not pinch_active and pinch_ratio < PINCH_CLOSE_THRESHOLD:
                    pinch_active = True
                    pinch_started_at = now
                    pinch_start_pointer = (target_x, target_y)

                if pinch_active and pinch_ratio > PINCH_OPEN_THRESHOLD:
                    pinch_duration = now - pinch_started_at
                    pinch_move_px = (
                        (target_x - pinch_start_pointer[0]) ** 2
                        + (target_y - pinch_start_pointer[1]) ** 2
                    ) ** 0.5
                    if drag_active:
                        mouse.release(button="left")
                        drag_active = False
                        cv2.putText(img, "Gesture: SLIDE END", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
                    elif pinch_duration <= TAP_MAX_DURATION_SECONDS and pinch_move_px <= TAP_MOVE_TOLERANCE_PX:
                        cv2.putText(img, "Gesture: PINCH", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
                    pinch_active = False

                if pinch_active and not drag_active and (now - pinch_started_at) >= DRAG_HOLD_SECONDS:
                    mouse.press(button="left")
                    drag_active = True
                if drag_active:
                    cv2.putText(img, "Gesture: SLIDE (DRAG)", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)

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
                frame_h, frame_w = img.shape[:2]
                target_x = round((x / max(1, frame_w)) * SCREEN_WIDTH)
                target_y = round((y / max(1, frame_h)) * SCREEN_HEIGHT)
                current_x, current_y = mouse.get_position()
                mouse.move(target_x - current_x, target_y - current_y, absolute=False, duration=0.2)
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
        cv2.imshow("FistMouse Camera", img)
        k = cv2.waitKey(10) & 0xFF
        if k == 27:
            break

except Exception as e:
    print(f"Error: {e}")
finally:
    if hands is not None:
        hands.close()
    if cam is not None:
        cam.release()
    cv2.destroyAllWindows()
