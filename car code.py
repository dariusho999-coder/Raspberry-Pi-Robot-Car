import time
import os
import cv2
import numpy as np
import RPi.GPIO as GPIO
from picamera2 import Picamera2

# ---------------- GPIO Setup ----------------
GPIO.setmode(GPIO.BCM)
 
# Right Motor
ENA, IN1, IN2 = 25, 23, 24
# Left Motor
ENB, IN3, IN4 = 9, 27, 22

GPIO.setup([ENA, ENB, IN1, IN2, IN3, IN4], GPIO.OUT)

pwm_right = GPIO.PWM(ENA, 1000)
pwm_left  = GPIO.PWM(ENB, 1000)

pwm_right.start(0)
pwm_left.start(0)

# ---------------- Camera Setup ----------------
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
 
# ---------------- PID Parameters ----------------
KP = 0.9
KI = 0.02
KD = 0.05

BASE_SPEED = 60
MAX_SPEED = 90

previous_error = 0
integral = 0
last_time = time.time()
 
# ---------------- Template Matching (changed to code 2 logic) ----------------
TEMPLATE_DIR = "templates"
os.makedirs(TEMPLATE_DIR, exist_ok=True)

MATCH_THRESHOLD = 0.75
SYMBOL_SEARCH_BOTTOM_RATIO = 0.95
PRINT_COOLDOWN = 0.8
STABLE_DETECT_FRAMES = 2
ACTION_COOLDOWN_SEC = 1.5

last_print_time = 0.0

def preprocess_template(crop_gray, size=(120, 120)):
    crop_eq = cv2.equalizeHist(crop_gray)
    h, w = crop_eq.shape

    diff = abs(h - w)
    top, bottom, left, right = 0, 0, 0, 0

    if h > w:
        left = diff // 2
        right = diff - left
    elif w > h:
        top = diff // 2
        bottom = diff - top

    crop_sq = cv2.copyMakeBorder(
        crop_eq, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=255
    )
    crop_pad = cv2.copyMakeBorder(
        crop_sq, 10, 10, 10, 10,
        cv2.BORDER_CONSTANT, value=255
    )
    tpl = cv2.resize(crop_pad, size, interpolation=cv2.INTER_AREA)
    return tpl

def load_templates():
    templates = {}
    for f in sorted(os.listdir(TEMPLATE_DIR)):
        if f.lower().endswith(".png"):
            path = os.path.join(TEMPLATE_DIR, f)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                templates[f] = img
    return templates

def detect_and_crop_symbol(frame_bgr):
    H, W, _ = frame_bgr.shape
    roi_bottom = int(H * SYMBOL_SEARCH_BOTTOM_RATIO)
    roi = frame_bgr[0:roi_bottom, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # code 2 style: stronger blur + adaptive threshold + stronger contour filtering
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    bin_inv = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        81, 8
    )

    k = np.ones((5, 5), np.uint8)
    bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, k)
    bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(bin_inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None, bin_inv

    valid_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        if 1000 < area < (W * roi_bottom * 0.6):
            x, y, w_box, h_box = cv2.boundingRect(c)

            margin = 5
            if x > margin and y > margin and (x + w_box) < (W - margin) and (y + h_box) < (roi_bottom - margin):
                ar = w_box / float(h_box)
                if 0.25 < ar < 4.0:
                    hull = cv2.convexHull(c)
                    hull_area = cv2.contourArea(hull)
                    if hull_area > 0:
                        solidity = area / hull_area
                        if solidity > 0.35:
                            valid_contours.append(c)

    if not valid_contours:
        return None, None, bin_inv

    c = max(valid_contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)

    pad = 12
    rx0 = max(0, x - pad)
    ry0 = max(0, y - pad)
    rx1 = min(W, x + w_box + pad)
    ry1 = min(roi_bottom, y + h_box + pad)

    crop_gray = gray[ry0:ry1, rx0:rx1]
    symbol_box = (rx0, ry0, rx1, ry1)

    return crop_gray, symbol_box, bin_inv

def match_symbol_from_crop(crop_gray, templates):
    if crop_gray is None or not templates:
        return None, 0.0

    processed_crop = preprocess_template(crop_gray, size=(120, 120))

    det_name = None
    det_score = 0.0

    for name, tpl in templates.items():
        res = cv2.matchTemplate(processed_crop, tpl, cv2.TM_CCOEFF_NORMED)
        score = res[0][0]
        if score > MATCH_THRESHOLD and score > det_score:
            det_score = score
            det_name = name

    return det_name, det_score

def clean_symbol_name(name):
    if name is None:
        return None
    display_name = name.split('.')[0]
    if '_' in display_name and display_name.rsplit('_', 1)[1].isdigit():
        display_name = display_name.rsplit('_', 1)[0]
    return display_name.upper()

def save_symbol_template_onscreen(crop_gray, disp_frame):
    if crop_gray is None:
        print("No clear symbol detected to save.")
        return None

    stop_motor()

    h, w = disp_frame.shape[:2]
    name_input = ""

    while True:
        prompt_disp = disp_frame.copy()

        cv2.rectangle(prompt_disp, (20, h // 2 - 60), (w - 20, h // 2 + 40), (0, 0, 0), -1)
        cv2.rectangle(prompt_disp, (20, h // 2 - 60), (w - 20, h // 2 + 40), (255, 255, 255), 2)

        cv2.putText(prompt_disp, "TYPE SYMBOL NAME", (30, h // 2 - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(prompt_disp, f"> {name_input}_", (30, h // 2 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        cv2.putText(prompt_disp, "ENTER = save, ESC = cancel", (30, h // 2 + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Camera", prompt_disp)
        k = cv2.waitKey(0) & 0xFF

        if k in [13, 10]:
            break
        elif k == 27:
            name_input = ""
            break
        elif k in [8, 127]:
            name_input = name_input[:-1]
        else:
            try:
                ch = chr(k)
                if ch.isalnum() or ch in ['-', '_']:
                    name_input += ch.upper()
            except:
                pass

    if name_input.strip() == "":
        return None

    idx = 1
    while os.path.exists(os.path.join(TEMPLATE_DIR, f"{name_input}_{idx}.png")):
        idx += 1

    tpl = preprocess_template(crop_gray, size=(120, 120))
    filename = os.path.join(TEMPLATE_DIR, f"{name_input}_{idx}.png")
    cv2.imwrite(filename, tpl)
    print(f"Saved template: {filename}")
    return filename

# ---------------- Color Ranges ----------------
LINE_COLOUR_RANGES = {
    "Red": {
        "lower_1": np.array([0, 100, 100]),
        "upper_1": np.array([10, 255, 255]),
        "lower_2": np.array([160, 100, 100]),
        "upper_2": np.array([180, 255, 255])
    },
    "Yellow": {
        "lower": np.array([20, 80, 80]),
        "upper": np.array([40, 255, 255])
    },
    "Black": {
        "lower": np.array([0, 0, 0]),
        "upper": np.array([180, 255, 70])
    }
}

# ---------------- Motor Control ----------------
def set_motor(left_speed, right_speed):
    if left_speed >= 0:
        GPIO.output(IN3, GPIO.HIGH)
        GPIO.output(IN4, GPIO.LOW)
    else:
        GPIO.output(IN3, GPIO.LOW)
        GPIO.output(IN4, GPIO.HIGH)
        left_speed = abs(left_speed)

    if right_speed >= 0:
        GPIO.output(IN1, GPIO.HIGH)
        GPIO.output(IN2, GPIO.LOW)
    else:
        GPIO.output(IN1, GPIO.LOW)
        GPIO.output(IN2, GPIO.HIGH)
        right_speed = abs(right_speed)

    left_speed = max(0, min(MAX_SPEED, left_speed))
    right_speed = max(0, min(MAX_SPEED, right_speed))

    pwm_left.ChangeDutyCycle(left_speed)
    pwm_right.ChangeDutyCycle(right_speed)

def stop_motor():
    pwm_left.ChangeDutyCycle(0)
    pwm_right.ChangeDutyCycle(0)

# ---------------- Helper ----------------
def get_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    c = max(contours, key=cv2.contourArea)
    return c, cv2.contourArea(c)

def contour_center(contour):
    if contour is None:
        return None
    M = cv2.moments(contour)
    if M["m00"] != 0:
        return int(M["m10"] / M["m00"])
    x, y, w_box, h_box = cv2.boundingRect(contour)
    return x + w_box // 2

def pid_follow(cx, w, current_base=BASE_SPEED):
    global previous_error, integral, last_time

    error = cx - (w // 2)
    current_time = time.time()
    dt = current_time - last_time
    last_time = current_time

    integral += error * dt
    derivative = (error - previous_error) / dt if dt > 0 else 0
    pid = KP * error + KI * integral + KD * derivative
    previous_error = error
    pid = max(-80, min(80, pid))

    if abs(error) > 100:
        if error > 0:
            set_motor(-75, 100)
        else:
            set_motor(100, -75)
    elif abs(error) > 80:
        base_turn = 45
        turn_boost = 1.5
        left_speed = base_turn - (pid * turn_boost)
        right_speed = base_turn + (pid * turn_boost)
        set_motor(left_speed, right_speed)
    else:
        left_speed = current_base - pid
        right_speed = current_base + pid
        set_motor(left_speed, right_speed)

def do_entry_turn(side):
    if side == "LEFT":
        set_motor(95, -70)
    elif side == "RIGHT":
        set_motor(-70, 95)
    elif side == "UP":
        set_motor(80, 80)

def do_exit_turn(side):
    if side == "LEFT":
        set_motor(95, -70)
    elif side == "RIGHT":
        set_motor(-70, 95)
    elif side == "UP":
        set_motor(80, 80)

def rotate_360():
    set_motor(100, -100)

# ---------------- Main Loop ----------------
try:
    last_seen_cx = 320
    templates = load_templates()
    print(f"Loaded {len(templates)} templates from '{TEMPLATE_DIR}'")

    # Line / junction state
    mode = "BLACK"
    target_color = None
    junction_side = None
    lost_counter = 0
    entry_boost_frames = 0
    exit_boost_frames = 0

    # Action state
    action_mode = "NONE"
    symbol_direction = None
    action_start_time = 0.0
    rotate_start_time = 0.0
    last_action_time = 0.0
    action_locked_symbol = None

    # Detection state
    raw_symbol_name = None
    raw_symbol_score = 0.0
    stable_symbol_name = None
    stable_symbol_count = 0
    confirmed_symbol_name = None
    confirmed_symbol_score = 0.0

    # Tunable values
    DETECT_AREA_SHORTCUT = 1800
    FOLLOW_AREA_MIN = 700
    LOST_LIMIT = 10
    ENTRY_BOOST = 8
    EXIT_BOOST = 8

    SYMBOL_ENTRY_BOOST = 8
    SYMBOL_EXIT_BOOST = 8
    SYMBOL_LOST_LIMIT = 10
    ROTATE_360_TIME = 3

    while True:
        frame_rgb = picam2.capture_array()
        frame_rgb = cv2.flip(frame_rgb, -1)

        # original-looking camera screen for display
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        h, w, _ = frame.shape

        # ---------------- Symbol Detection ALWAYS ON ----------------
        crop_gray, symbol_box, bin_sym = detect_and_crop_symbol(frame)
        raw_match_name, raw_match_score = match_symbol_from_crop(crop_gray, templates)
        raw_symbol_name = clean_symbol_name(raw_match_name)
        raw_symbol_score = raw_match_score

        if raw_symbol_name is not None:
            if raw_symbol_name == stable_symbol_name:
                stable_symbol_count += 1
                confirmed_symbol_score = raw_symbol_score
            else:
                stable_symbol_name = raw_symbol_name
                stable_symbol_count = 1
                confirmed_symbol_score = raw_symbol_score
        else:
            stable_symbol_name = None
            stable_symbol_count = 0
            confirmed_symbol_score = 0.0

        if stable_symbol_count >= STABLE_DETECT_FRAMES:
            confirmed_symbol_name = stable_symbol_name
        else:
            confirmed_symbol_name = None

        now = time.time()
        if confirmed_symbol_name is not None and now - last_print_time > PRINT_COOLDOWN:
            print(f"Detected symbol: {confirmed_symbol_name}  score={confirmed_symbol_score:.2f}")
            last_print_time = now

        # ---------------- Bottom ROI for line following ----------------
        roi = frame[int(h * 0.4):h, :]
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        mask_black = cv2.inRange(
            hsv,
            LINE_COLOUR_RANGES["Black"]["lower"],
            LINE_COLOUR_RANGES["Black"]["upper"]
        )

        mask_yellow = cv2.inRange(
            hsv,
            LINE_COLOUR_RANGES["Yellow"]["lower"],
            LINE_COLOUR_RANGES["Yellow"]["upper"]
        )

        mask_red = cv2.bitwise_or(
            cv2.inRange(hsv, LINE_COLOUR_RANGES["Red"]["lower_1"], LINE_COLOUR_RANGES["Red"]["upper_1"]),
            cv2.inRange(hsv, LINE_COLOUR_RANGES["Red"]["lower_2"], LINE_COLOUR_RANGES["Red"]["upper_2"])
        )

        kernel = np.ones((5, 5), np.uint8)
        mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_OPEN, kernel)
        mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)

        cnt_b, area_b = get_largest_contour(mask_black)
        cnt_y, area_y = get_largest_contour(mask_yellow)
        cnt_r, area_r = get_largest_contour(mask_red)

        red_left_area = cv2.countNonZero(mask_red[:, :w // 2])
        red_right_area = cv2.countNonZero(mask_red[:, w // 2:])
        yellow_left_area = cv2.countNonZero(mask_yellow[:, :w // 2])
        yellow_right_area = cv2.countNonZero(mask_yellow[:, w // 2:])

        # ---------------- Start new action only if idle ----------------
        if action_mode == "NONE" and (time.time() - last_action_time) > ACTION_COOLDOWN_SEC:
            if mode == "BLACK":
                if area_r > DETECT_AREA_SHORTCUT:
                    target_color = "RED"
                    junction_side = "LEFT" if red_left_area > red_right_area else "RIGHT"
                    entry_boost_frames = ENTRY_BOOST
                    mode = "ENTRY"

                elif area_y > DETECT_AREA_SHORTCUT:
                    target_color = "YELLOW"
                    junction_side = "LEFT" if yellow_left_area > yellow_right_area else "RIGHT"
                    entry_boost_frames = ENTRY_BOOST
                    mode = "ENTRY"

                elif confirmed_symbol_name is not None:
                    action_locked_symbol = confirmed_symbol_name

                    if action_locked_symbol == "LEFT":
                        symbol_direction = "LEFT"
                        action_mode = "SYMBOL_ENTRY"
                        entry_boost_frames = SYMBOL_ENTRY_BOOST
                        exit_boost_frames = SYMBOL_EXIT_BOOST
                        lost_counter = 0
                        print("ACTION: enter LEFT")
                        last_action_time = time.time()

                    elif action_locked_symbol == "RIGHT":
                        symbol_direction = "RIGHT"
                        action_mode = "SYMBOL_ENTRY"
                        entry_boost_frames = SYMBOL_ENTRY_BOOST
                        exit_boost_frames = SYMBOL_EXIT_BOOST
                        lost_counter = 0
                        print("ACTION: enter RIGHT")
                        last_action_time = time.time()

                    elif action_locked_symbol in ["UP", "FORWARD"]:
                        symbol_direction = "UP"
                        action_mode = "SYMBOL_ENTRY"
                        entry_boost_frames = SYMBOL_ENTRY_BOOST
                        exit_boost_frames = SYMBOL_EXIT_BOOST
                        lost_counter = 0
                        print("ACTION: enter UP")
                        last_action_time = time.time()

                    elif action_locked_symbol in ["WARNING", "STOP"]:
                        action_mode = "SYMBOL_STOP"
                        action_start_time = time.time()
                        print("ACTION: stop 4 seconds")
                        last_action_time = time.time()

                    elif action_locked_symbol in ["360", "ROTATE360", "ROTATE_360", "RECYCLE"]:
                        action_mode = "SYMBOL_ROTATE"
                        rotate_start_time = time.time()
                        print("ACTION: rotate 360")
                        last_action_time = time.time()

        # ---------------- Color shortcut state machine ----------------
        if action_mode == "NONE":
            if mode == "ENTRY":
                if junction_side == "LEFT":
                    set_motor(100, -75)
                else:
                    set_motor(-75, 100)

                entry_boost_frames -= 1
                if entry_boost_frames <= 0:
                    mode = "SHORTCUT"
                    lost_counter = 0

            elif mode == "SHORTCUT":
                if target_color == "RED":
                    contour = cnt_r
                    area_c = area_r
                else:
                    contour = cnt_y
                    area_c = area_y

                if contour is not None and area_c > FOLLOW_AREA_MIN:
                    cx = contour_center(contour)
                    last_seen_cx = cx
                    pid_follow(cx, w, BASE_SPEED)
                    lost_counter = 0
                else:
                    lost_counter += 1
                    if junction_side == "LEFT":
                        set_motor(85, -65)
                    else:
                        set_motor(-65, 85)

                    if lost_counter > LOST_LIMIT:
                        mode = "EXIT"
                        exit_boost_frames = EXIT_BOOST
                        lost_counter = 0

            elif mode == "EXIT":
                if junction_side == "LEFT":
                    set_motor(95, -70)
                else:
                    set_motor(-70, 95)

                exit_boost_frames -= 1
                if exit_boost_frames <= 0:
                    mode = "BLACK"
                    target_color = None
                    junction_side = None
                    lost_counter = 0

            elif mode == "BLACK":
                contour = cnt_b
                if contour is not None and area_b > FOLLOW_AREA_MIN:
                    cx = contour_center(contour)
                    last_seen_cx = cx
                    pid_follow(cx, w, BASE_SPEED)
                else:
                    if last_seen_cx > w // 2:
                        set_motor(-80, 100)
                    else:
                        set_motor(100, -80)

        # ---------------- Separated symbol action state machine ----------------
        else:
            if action_mode == "SYMBOL_ENTRY":
                do_entry_turn(symbol_direction)
                entry_boost_frames -= 1
                if entry_boost_frames <= 0:
                    action_mode = "SYMBOL_SHORTCUT"
                    lost_counter = 0

            elif action_mode == "SYMBOL_SHORTCUT":
                contour = cnt_b
                area_c = area_b

                if contour is not None and area_c > FOLLOW_AREA_MIN:
                    cx = contour_center(contour)
                    last_seen_cx = cx
                    pid_follow(cx, w, BASE_SPEED)
                    lost_counter = 0
                else:
                    lost_counter += 1

                    if symbol_direction == "LEFT":
                        set_motor(85, -65)
                    elif symbol_direction == "RIGHT":
                        set_motor(-65, 85)
                    else:
                        set_motor(75, 75)

                    if lost_counter > SYMBOL_LOST_LIMIT:
                        action_mode = "SYMBOL_EXIT"
                        lost_counter = 0

            elif action_mode == "SYMBOL_EXIT":
                do_exit_turn(symbol_direction)
                exit_boost_frames -= 1
                if exit_boost_frames <= 0:
                    action_mode = "NONE"
                    symbol_direction = None
                    action_locked_symbol = None
                    lost_counter = 0

            elif action_mode == "SYMBOL_STOP":
                stop_motor()
                if time.time() - action_start_time >= 4.0:
                    action_mode = "NONE"
                    action_locked_symbol = None

            elif action_mode == "SYMBOL_ROTATE":
                rotate_360()
                if time.time() - rotate_start_time >= ROTATE_360_TIME:
                    stop_motor()
                    time.sleep(0.2)
                    action_mode = "NONE"
                    action_locked_symbol = None

        # ---------------- Display ----------------
        if symbol_box is not None:
            x0, y0, x1, y1 = symbol_box
            if confirmed_symbol_name is not None:
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(frame, f"{confirmed_symbol_name} ({confirmed_symbol_score:.2f})",
                            (x0, max(20, y0 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.putText(frame, "Unknown / press T",
                            (x0, max(20, y0 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.putText(frame, f"Mode: {mode}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Action: {action_mode}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Camera", frame)

        if bin_sym is not None:
            cv2.imshow("Binary Symbol", bin_sym)

        # ---------------- Keyboard ----------------
        key = cv2.waitKey(1) & 0xFF

        if key == ord('t'):
            saved = save_symbol_template_onscreen(crop_gray, frame)
            if saved is not None:
                templates = load_templates()

        elif key == ord('q'):
            break

finally:
    stop_motor()
    GPIO.cleanup()
    cv2.destroyAllWindows()
