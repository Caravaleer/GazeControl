import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarkerResult
import cv2 as cv
import time
import pyautogui

# --- PYAUTOGUI SETUP ---
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()

CURSOR_X, CURSOR_Y = SCREEN_W / 2, SCREEN_H / 2

# --- SHARED VARIABLES ---
CURRENT_YAW = 0.5
CURRENT_PITCH = 0.5
FACE_DETECTED = False
BLENDSHAPES = {}

# Movement Variables
SMOOTHED_DX = 0.0
SMOOTHED_DY = 0.0

# Expression State Variables
LAST_SMIRK_TIME = 0.0
IS_DRAGGING = False

# Eyebrow State Machine Variables
BROW_RAISE_START_TIME = 0.0
IS_BROW_RAISED = False
LAST_QUICK_RAISE_TIME = 0.0

# Click Variables
LAST_CLICK_TIME = 0.0


def on_trackbar(val):
    pass


# --- SAFELY CAPTURE RESULTS ---
def save_result(result: FaceLandmarkerResult, image: mp.Image, timestamp_ms: int):
    global CURRENT_YAW, CURRENT_PITCH, FACE_DETECTED, BLENDSHAPES

    if result.face_landmarks and result.face_blendshapes:
        FACE_DETECTED = True
        landmarks = result.face_landmarks[0]

        for category in result.face_blendshapes[0]:
            BLENDSHAPES[category.category_name] = category.score

        # Joystick Landmarks
        nose = landmarks[4]
        left_edge = landmarks[234]
        right_edge = landmarks[454]
        top_edge = landmarks[10]
        bottom_edge = landmarks[152]

        face_width = right_edge.x - left_edge.x
        if face_width > 0:
            CURRENT_YAW = (nose.x - left_edge.x) / face_width

        face_height = bottom_edge.y - top_edge.y
        if face_height > 0:
            CURRENT_PITCH = (nose.y - top_edge.y) / face_height
    else:
        FACE_DETECTED = False


# --- MAIN LOOP ---
def main():
    global SMOOTHED_DX, SMOOTHED_DY, CURSOR_X, CURSOR_Y
    global LAST_SMIRK_TIME, IS_DRAGGING
    global BROW_RAISE_START_TIME, IS_BROW_RAISED, LAST_QUICK_RAISE_TIME
    global LAST_CLICK_TIME

    model_path = "D:/Software/mediapipe_model/face_landmarker.task"

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_faces=1,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        result_callback=save_result)

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        cap = cv.VideoCapture(0)
        start_time = time.time()
        last_timestamp_ms = -1

        window_name = 'Facial Command HUD (Press Q to quit)'
        cv.namedWindow(window_name)

        cv.createTrackbar('Deadzone %', window_name, 15, 50, on_trackbar)
        cv.createTrackbar('Speed', window_name, 25, 60, on_trackbar)

        CURSOR_X, CURSOR_Y = pyautogui.position()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            frame = cv.flip(frame, 1)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

            ts = int((time.time() - start_time) * 1000)
            if ts <= last_timestamp_ms:
                ts = last_timestamp_ms + 1
            last_timestamp_ms = ts

            landmarker.detect_async(mp_image, ts)

            current_time = time.time()
            action_text = "Tracking..."

            if FACE_DETECTED and BLENDSHAPES:
                # ---------------------------------------------------------
                # 1. MOVEMENT (Nose Joystick)
                # ---------------------------------------------------------
                deadzone = cv.getTrackbarPos('Deadzone %', window_name) / 100.0
                speed = cv.getTrackbarPos('Speed', window_name)
                smoothing_factor = 0.85

                dz_min, dz_max = 0.5 - deadzone, 0.5 + deadzone
                target_dx, target_dy = 0, 0

                if CURRENT_YAW > dz_max:
                    target_dx = speed
                elif CURRENT_YAW < dz_min:
                    target_dx = -speed

                if CURRENT_PITCH < dz_min:
                    target_dy = -speed
                elif CURRENT_PITCH > dz_max:
                    target_dy = speed

                SMOOTHED_DX = (SMOOTHED_DX * smoothing_factor) + (target_dx * (1.0 - smoothing_factor))
                SMOOTHED_DY = (SMOOTHED_DY * smoothing_factor) + (target_dy * (1.0 - smoothing_factor))

                if abs(SMOOTHED_DX) > 0.1 or abs(SMOOTHED_DY) > 0.1:
                    CURSOR_X = max(0, min(SCREEN_W, CURSOR_X + SMOOTHED_DX))
                    CURSOR_Y = max(0, min(SCREEN_H, CURSOR_Y + SMOOTHED_DY))
                    pyautogui.moveTo(int(CURSOR_X), int(CURSOR_Y))

                # ---------------------------------------------------------
                # 2. LEFT CLICK (Deliberate Blink)
                # ---------------------------------------------------------
                blink_left = BLENDSHAPES.get('eyeBlinkLeft', 0)
                blink_right = BLENDSHAPES.get('eyeBlinkRight', 0)

                # Threshold is 0.65 to ensure it's a firm, intentional blink, not a flutter
                if blink_left > 0.65 and blink_right > 0.65:
                    if current_time - LAST_CLICK_TIME > 0.6:  # 0.6s cooldown
                        pyautogui.click()
                        action_text = "LEFT CLICK! (Blink)"
                        LAST_CLICK_TIME = current_time

                # ---------------------------------------------------------
                # 3. SMIRK NAVIGATION (Browser Tabs)
                # ---------------------------------------------------------
                if current_time - LAST_SMIRK_TIME > 1.5:
                    smirk_left = BLENDSHAPES.get('mouthSmileLeft', 0)
                    smirk_right = BLENDSHAPES.get('mouthSmileRight', 0)

                    if smirk_left > 0.55 and smirk_right < 0.2:
                        pyautogui.hotkey('ctrl', 'shift', 'tab')
                        action_text = "<- PREV TAB (Left Smirk)"
                        LAST_SMIRK_TIME = current_time
                    elif smirk_right > 0.55 and smirk_left < 0.2:
                        pyautogui.hotkey('ctrl', 'tab')
                        action_text = "NEXT TAB -> (Right Smirk)"
                        LAST_SMIRK_TIME = current_time

                # ---------------------------------------------------------
                # 4. JAW CLENCH (Click and Drag)
                # ---------------------------------------------------------
                jaw_clench = (BLENDSHAPES.get('mouthPressLeft', 0) + BLENDSHAPES.get('mouthPressRight', 0)) / 2

                if jaw_clench > 0.5:
                    if not IS_DRAGGING:
                        pyautogui.mouseDown()
                        IS_DRAGGING = True
                    action_text = "DRAGGING (Jaw Clench)"
                else:
                    if IS_DRAGGING:
                        pyautogui.mouseUp()
                        IS_DRAGGING = False
                        action_text = "DROPPED"

                # ---------------------------------------------------------
                # 5. EYEBROW CONTROLS (Scroll & Right-Click)
                # ---------------------------------------------------------
                brow_up = BLENDSHAPES.get('browInnerUp', 0)
                brow_down = (BLENDSHAPES.get('browDownLeft', 0) + BLENDSHAPES.get('browDownRight', 0)) / 2

                if brow_down > 0.5:
                    pyautogui.scroll(-35)
                    action_text = "SCROLL DOWN (Furrow)"
                elif brow_up > 0.5:
                    if not IS_BROW_RAISED:
                        IS_BROW_RAISED = True
                        BROW_RAISE_START_TIME = current_time
                    else:
                        if current_time - BROW_RAISE_START_TIME > 0.3:
                            pyautogui.scroll(35)
                            action_text = "SCROLL UP (Sustained Raise)"
                            LAST_QUICK_RAISE_TIME = 0
                else:
                    if IS_BROW_RAISED:
                        IS_BROW_RAISED = False
                        if current_time - BROW_RAISE_START_TIME <= 0.3:
                            if current_time - LAST_QUICK_RAISE_TIME < 0.6:
                                pyautogui.rightClick()
                                action_text = "RIGHT CLICK! (Double Raise)"
                                LAST_QUICK_RAISE_TIME = 0
                            else:
                                LAST_QUICK_RAISE_TIME = current_time

                cv.putText(frame, action_text, (10, 40), cv.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)

                if IS_DRAGGING:
                    cv.putText(frame, "[L-MOUSE HELD]", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            else:
                cv.putText(frame, "Looking for face...", (10, 40), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if IS_DRAGGING:
                    pyautogui.mouseUp()
                    IS_DRAGGING = False

            cv.imshow(window_name, frame)

            if cv.waitKey(1) == ord('q'):
                break

        cap.release()
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()