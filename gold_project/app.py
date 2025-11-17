# app.py
import cv2
import mediapipe as mp
import numpy as np
import os

# ------------------- LOAD CHAIN -------------------
CHAIN_PATH = "Gemini_Generated_Image_7krou97krou97kro_backgroud removed.png"
if not os.path.exists(CHAIN_PATH):
    raise FileNotFoundError("Put 'chain.png' in this folder!")

chain_orig = cv2.imread(CHAIN_PATH, cv2.IMREAD_UNCHANGED)
if chain_orig is None:
    raise ValueError("chain.png invalid!")

# Add alpha if missing
if chain_orig.shape[2] == 3:
    h, w = chain_orig.shape[:2]
    alpha = np.full((h, w, 1), 255, np.uint8)
    chain_orig = np.dstack([chain_orig, alpha])

# Resize
BASE_WIDTH = 250
h, w = chain_orig.shape[:2]
scale = BASE_WIDTH / w
chain_orig = cv2.resize(chain_orig, (int(w * scale), int(h * scale)))
chain_h, chain_w = chain_orig.shape[:2]

# ------------------- MediaPipe: Face Detection + Mesh -------------------
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,  # 0 = close, 1 = far
    min_detection_confidence=0.3
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# Landmarks
JAW_LEFT = 234
JAW_RIGHT = 454
CHIN = 152

# ------------------- OVERLAY -------------------
def overlay(bg, ov, x, y, angle=0, scale=1.0):
    h, w = ov.shape[:2]
    nw, nh = int(w * scale), int(h * scale)
    if nw <= 0 or nh <= 0: return bg
    ov = cv2.resize(ov, (nw, nh))
    center = (nw // 2, nh // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    ov = cv2.warpAffine(ov, M, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
    x, y = x - center[0], y - center[1]
    bh, bw = bg.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(bw, x + nw), min(bh, y + nh)
    if x1 >= x2 or y1 >= y2: return bg
    ox1, oy1 = max(0, -x), max(0, -y)
    ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)
    ov_crop = ov[oy1:oy2, ox1:ox2]
    bg_crop = bg[y1:y2, x1:x2]
    alpha = ov_crop[:, :, 3:4] / 255.0
    for c in range(3):
        bg_crop[:, :, c] = (1 - alpha[:,:,0]) * bg_crop[:, :, c] + alpha[:,:,0] * ov_crop[:, :, c]
    bg[y1:y2, x1:x2] = bg_crop
    return bg

# ------------------- MAIN LOOP -------------------
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

print("FACE + CHAIN DETECTED (YOUR FACE WILL WORK NOW)")
print("   → Move CLOSER to camera")
print("   → Face should fill 40% of screen")
print("   → Press 'q' to quit\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]

    # Auto brightness
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    if brightness < 80:
        frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=30)

    # STEP 1: Face Detection (finds small faces)
    detection_results = face_detection.process(rgb)
    face_detected = False
    chain_placed = False

    if detection_results.detections:
        face_detected = True
        detection = detection_results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        x1 = int(bbox.xmin * w)
        y1 = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)
        x2, y2 = x1 + bw, y1 + bh

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Only run Face Mesh if face is BIG ENOUGH
        if bw > 120 and bh > 120:  # Face size threshold
            mesh_results = face_mesh.process(rgb)
            if mesh_results.multi_face_landmarks:
                lm = mesh_results.multi_face_landmarks[0].landmark

                try:
                    jl = lm[JAW_LEFT]
                    jr = lm[JAW_RIGHT]
                    ch = lm[CHIN]

                    jaw_l = np.array([jl.x * w, jl.y * h])
                    jaw_r = np.array([jr.x * w, jr.y * h])
                    chin_pt = np.array([ch.x * w, ch.y * h])

                    neck = (jaw_l + jaw_r) / 2
                    neck[1] = chin_pt[1] + abs(neck[1] - chin_pt[1]) * 0.6

                    face_width = abs(jaw_r[0] - jaw_l[0])
                    scale = max(0.7, min(face_width * 1.4 / chain_w, 3.0))
                    tilt = (jaw_l[1] - jaw_r[1]) * 0.3
                    yaw = np.clip(tilt, -30, 30)

                    frame = overlay(frame, chain_orig, int(neck[0]), int(neck[1]), yaw, scale)
                    chain_placed = True

                    cv2.circle(frame, (int(neck[0]), int(neck[1])), 6, (0,255,0), -1)

                except: pass

    # Status
    status = "CHAIN ON" if chain_placed else ("FACE FOUND" if face_detected else "MOVE CLOSER")
    color = (0,255,0) if chain_placed else (0,255,255) if face_detected else (0,0,255)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, "GET CLOSER TO CAMERA", (10, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv2.putText(frame, "Face size needed: >120px", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    cv2.imshow("FACE DETECTED + CHAIN", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()