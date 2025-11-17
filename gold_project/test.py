# advanced_gold_chain_fit_CLEAN.py
# CLEAN VERSION → ONLY CHAIN + GREEN NECK DOT + SWING
# • No arrows, no text overlays, no boxes
# • Green dot = neck anchor (blinks every 10 frames)
# • Chain hangs from neck, swings with head, 20% upward shift

import cv2
import mediapipe as mp
import numpy as np
import os
import math
from collections import deque

# ================== CONFIG ==================
CHAIN_FOLDER = "chains"
os.makedirs(CHAIN_FOLDER, exist_ok=True)

# Load chains
chains = []
chain_names = []
print("Loading chains from 'chains/'...")
for file in sorted(os.listdir(CHAIN_FOLDER)):
    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
        path = os.path.join(CHAIN_FOLDER, file)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.shape[2] == 3:
                h, w = img.shape[:2]
                alpha = np.full((h, w, 1), 255, np.uint8)
                img = np.dstack([img, alpha])
            chains.append(img)
            chain_names.append(os.path.splitext(file)[0])
            print(f"   Check: {file}")

if not chains:
    raise FileNotFoundError("Error: Put chain PNGs in 'chains/' folder!")

# ================== CHAIN STATE ==================
current_idx = 0
BASE_WIDTH = 300

def load_chain():
    global chain_img, chain_h, chain_w, original_chain
    img = chains[current_idx]
    h, w = img.shape[:2]
    scale = BASE_WIDTH / w
    chain_img = cv2.resize(img, (int(w * scale), int(h * scale)))
    original_chain = chain_img.copy()
    chain_h, chain_w = chain_img.shape[:2]

load_chain()

# ================== MEDIAPIPE ==================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmarks
JAW_LEFT = 234
JAW_RIGHT = 454
CHIN = 152
NOSE_TIP = 4

# Buffers
neck_buffer = deque(maxlen=8)
scale_buffer = deque(maxlen=6)
tilt_buffer = deque(maxlen=5)

# ================== NECK DETECTION ==================
def get_accurate_neck_position(landmarks, img_w, img_h):
    jaw_l = np.array([landmarks[JAW_LEFT].x * img_w, landmarks[JAW_LEFT].y * img_h])
    jaw_r = np.array([landmarks[JAW_RIGHT].x * img_w, landmarks[JAW_RIGHT].y * img_h])
    chin = np.array([landmarks[CHIN].x * img_w, landmarks[CHIN].y * img_h])
    nose = np.array([landmarks[NOSE_TIP].x * img_w, landmarks[NOSE_TIP].y * img_h])

    jaw_mid = (jaw_l + jaw_r) / 2
    face_length = np.linalg.norm(nose - chin)
    jaw_width = np.linalg.norm(jaw_r - jaw_l)

    vertical_offset = face_length * 0.3
    width_factor = min(jaw_width / img_w, 0.3)
    vertical_offset += width_factor * face_length * 0.8

    neck_x = jaw_mid[0]
    neck_y = chin[1] + vertical_offset

    neck_pos = np.array([neck_x, neck_y])
    neck_buffer.append(neck_pos)
    return np.mean(neck_buffer, axis=0).astype(int)

# ================== HEAD POSE (TILT) ==================
def get_head_tilt(landmarks, img_w, img_h):
    try:
        image_points = np.float32([
            [landmarks[NOSE_TIP].x * img_w, landmarks[NOSE_TIP].y * img_h],
            [landmarks[CHIN].x * img_w, landmarks[CHIN].y * img_h],
            [landmarks[JAW_LEFT].x * img_w, landmarks[JAW_LEFT].y * img_h],
            [landmarks[JAW_RIGHT].x * img_w, landmarks[JAW_RIGHT].y * img_h],
        ])
        model_points = np.float32([[0,0,0], [0,-70,-50], [-80,-30,-50], [80,-30,-50]])
        focal = img_w * 0.8
        center = (img_w/2, img_h/2)
        camera_matrix = np.array([[focal,0,center[0]],[0,focal,center[1]],[0,0,1]], dtype=np.float32)

        success, rvec, tvec = cv2.solvePnP(model_points, image_points, camera_matrix, None,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
        if not success: return 0, 500

        rot_mat, _ = cv2.Rodrigues(rvec)
        yaw = math.degrees(math.asin(-rot_mat[0,2]))
        tilt_buffer.append(yaw)
        return np.mean(tilt_buffer), tvec[2][0]
    except:
        return 0, 500

# ================== SCALING ==================
def calculate_optimal_scale(landmarks, img_w, img_h, chain_w, depth):
    jaw_l = np.array([landmarks[JAW_LEFT].x * img_w, landmarks[JAW_LEFT].y * img_h])
    jaw_r = np.array([landmarks[JAW_RIGHT].x * img_w, landmarks[JAW_RIGHT].y * img_h])
    jaw_width = np.linalg.norm(jaw_r - jaw_l)

    face_ratio = jaw_width / img_w
    target_w = jaw_width * (1.4 + face_ratio * 0.8)
    scale = target_w / chain_w

    ref_depth = 500
    depth_factor = ref_depth / max(depth, 50)
    scale *= np.clip(depth_factor * 0.95, 0.8, 1.2)

    scale = np.clip(scale, 0.5, 3.5)
    scale_buffer.append(scale)
    return np.mean(scale_buffer)

# ================== OVERLAY ==================
def overlay_chain(bg, chain, x, y):
    h, w = chain.shape[:2]
    if h <= 0 or w <= 0: return bg

    y1, y2 = max(0, y), min(bg.shape[0], y + h)
    x1, x2 = max(0, x), min(bg.shape[1], x + w)
    if y1 >= y2 or x1 >= x2: return bg

    chain_crop = chain[y1-y:y2-y, x1-x:x2-x, :]
    bg_crop = bg[y1:y2, x1:x2].copy()
    alpha = chain_crop[:, :, 3:4] / 255.0

    for c in range(3):
        bg_crop[:, :, c] = (1 - alpha[:,:,0]) * bg_crop[:,:,c] + alpha[:,:,0] * chain_crop[:,:,c]

    bg[y1:y2, x1:x2] = bg_crop
    return bg

# ================== SWIPE TO CHANGE CHAIN ==================
dragging = False
start_x = 0

def mouse_callback(event, x, y, flags, param):
    global current_idx, dragging, start_x
    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = True
        start_x = x
    elif event == cv2.EVENT_LBUTTONUP and dragging:
        dx = x - start_x
        if abs(dx) > 60:
            current_idx = (current_idx + (1 if dx < 0 else -1)) % len(chains)
            load_chain()
            neck_buffer.clear()
            scale_buffer.clear()
            tilt_buffer.clear()
        dragging = False

cv2.namedWindow("CLEAN CHAIN FIT")
cv2.setMouseCallback("CLEAN CHAIN FIT", mouse_callback)

# ================== MAIN LOOP ==================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

frame_count = 0
prev_depth = 500

print("\n" + "="*40)
print("CLEAN CHAIN FIT – PURE IMAGE")
print("• Swipe left/right to change chain")
print("• Press 'q' to quit")
print("="*40 + "\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    frame_count += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w = frame.shape[:2]

    # Auto-brightness (optional, keeps it clean)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    br = np.mean(gray)
    if br < 90:
        frame = cv2.convertScaleAbs(frame, alpha=1.7, beta=45)
    elif br > 180:
        frame = cv2.convertScaleAbs(frame, alpha=0.9, beta=-20)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # Neck point (green dot)
        neck = get_accurate_neck_position(lm, w, h)

        # Tilt & depth
        tilt, depth = get_head_tilt(lm, w, h)
        depth = prev_depth * 0.7 + depth * 0.3
        prev_depth = depth

        # Scale
        scale = calculate_optimal_scale(lm, w, h, chain_w, depth)

        # Resize & rotate
        new_w = int(chain_w * scale)
        new_h = int(chain_h * scale)
        if new_w > 0 and new_h > 0:
            resized = cv2.resize(original_chain, (new_w, new_h))
            center = (new_w // 2, new_h // 2)
            M = cv2.getRotationMatrix2D(center, tilt, 1.0)

            cos = np.abs(M[0,0])
            sin = np.abs(M[0,1])
            new_w_rot = int((new_h * sin) + (new_w * cos))
            new_h_rot = int((new_h * cos) + (new_w * sin))

            M[0,2] += (new_w_rot / 2) - center[0]
            M[1,2] += (new_h_rot / 2) - center[1]

            rotated = cv2.warpAffine(resized, M, (new_w_rot, new_h_rot),
                                     borderValue=(0,0,0,0))

            # Hang from neck + 15% face-height offset + 20% upward shift
            face_height = np.linalg.norm(
                np.array([lm[NOSE_TIP].x * w, lm[NOSE_TIP].y * h]) -
                np.array([lm[CHIN].x * w, lm[CHIN].y * h])
            )
            hang_offset = int(face_height * 0.15)
            x = neck[0] - (new_w_rot // 2)
            y = neck[1] + hang_offset - int(new_h_rot * 0.20)   # 20% up

            frame = overlay_chain(frame, rotated, x, y)

        # Green dot (blinks every 10 frames)
        if frame_count % 10 == 0:
            cv2.circle(frame, tuple(neck), 5, (0, 255, 0), -1)

    cv2.imshow("CLEAN CHAIN FIT", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord('q') or k == 27:
        break
    # Arrow keys also change chain
    elif k == 81 or k == 2:  # left
        current_idx = (current_idx - 1) % len(chains)
        load_chain()
        neck_buffer.clear(); scale_buffer.clear(); tilt_buffer.clear()
    elif k == 83 or k == 3:  # right
        current_idx = (current_idx + 1) % len(chains)
        load_chain()
        neck_buffer.clear(); scale_buffer.clear(); tilt_buffer.clear()

cap.release()
cv2.destroyAllWindows()
print("\nSession ended.")