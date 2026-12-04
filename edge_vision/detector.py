import base64
import random
import threading
import time
from pathlib import Path
import cv2
import numpy as np
import requests
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = Path("edge_vision/best.onnx")
BACKEND_URL = "http://localhost:8000/api/audit"
CONFIDENCE_THRESHOLD = 0.50
MAX_BOX_SCREEN_RATIO = 0.42
DEFECT_ALERT_RATIO = 0.05
COOLDOWN_SECONDS = 12
TARGET_CLASSES = {"apple", "banana", "orange"}


def refine_species_by_geometry(label: str, width: int, height: int) -> str:
    """Corrects species mix-ups using bounding-box aspect ratio (bananas are elongated, apples are round)."""
    if height == 0:
        return label
    aspect = width / float(height)
    if label == "banana" and 0.72 <= aspect <= 1.38:
        return "apple"
    return label


def assess_crop_spoilage(crop_bgr: np.ndarray, label: str) -> tuple[bool, float]:
    """
    Species-aware HSV spoilage analyzer:
      - Oranges: detects blue-green/gray Penicillium mold & dark brown decay while ignoring screen glare.
      - Apples & Bananas: detects dark brown/black necrotic lesions & dull gray-green mold.
    """
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 12:
        return False, 0.0

    # Sample inner 70% of box to avoid background pixels around fruit edges
    h, w, _ = crop_bgr.shape
    pad_y, pad_x = int(h * 0.15), int(w * 0.15)
    inner = crop_bgr[pad_y:h - pad_y, pad_x:w - pad_x]
    if inner.size == 0:
        inner = crop_bgr

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    total_pixels = float(inner.shape[0] * inner.shape[1])

    if label == "orange":
        # 1. Blue-green / teal / olive citrus mold (Hue 32-135, low-to-mid saturation)
        citrus_mold = cv2.inRange(hsv, (32, 15, 35), (135, 160, 200))
        # 2. Dark brown / black soft rot
        citrus_rot = cv2.inRange(hsv, (0, 20, 10), (25, 255, 90))
        # 3. Dull chalky/desaturated patches (excluding bright white phone glare V > 215)
        chalky_mold = cv2.inRange(hsv, (0, 0, 120), (180, 48, 215))

        defect_mask = cv2.bitwise_or(citrus_mold, citrus_rot)
        defect_mask = cv2.bitwise_or(defect_mask, chalky_mold)
        defect_ratio = float(np.count_nonzero(defect_mask)) / total_pixels
        return (defect_ratio >= 0.16), round(defect_ratio, 2)

    # Apples & Bananas
    dark_rot_mask = cv2.inRange(hsv, (0, 20, 12), (30, 255, 85))
    green_mold_mask = cv2.inRange(hsv, (25, 12, 40), (95, 85, 165))
    chalky_lesion = cv2.inRange(hsv, (0, 0, 130), (180, 40, 215))

    defect_mask = cv2.bitwise_or(dark_rot_mask, green_mold_mask)
    defect_mask = cv2.bitwise_or(defect_mask, chalky_lesion)
    defect_ratio = float(np.count_nonzero(defect_mask)) / total_pixels
    return (defect_ratio >= 0.18), round(defect_ratio, 2)


def get_simulated_sensor_data(has_spoilage: bool) -> dict:
    if has_spoilage:
        return {
            "zone_id": "COLD-TRUCK-04",
            "temp_c": round(random.uniform(8.8, 13.8), 1),
            "humidity_pct": round(random.uniform(91.5, 97.5), 1),
            "transit_hours": random.randint(42, 78),
            "ethylene_ppm": round(random.uniform(22.0, 44.0), 1),
        }
    return {
        "zone_id": "COLD-TRUCK-04",
        "temp_c": round(random.uniform(2.2, 4.0), 1),
        "humidity_pct": round(random.uniform(85.0, 89.0), 1),
        "transit_hours": random.randint(4, 20),
        "ethylene_ppm": round(random.uniform(1.0, 3.2), 1),
    }


def encode_frame_base64(frame) -> str:
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode("utf-8")


def send_audit_async(payload: dict):
    try:
        resp = requests.post(BACKEND_URL, json=payload, timeout=15)
        if resp.ok:
            print("\n[AUDIT SAVED]:", resp.json())
        else:
            print(f"\n[BACKEND HTTP {resp.status_code}]:", resp.text[:200])
    except requests.exceptions.RequestException as err:
        print(f"\n[BACKEND UNREACHABLE]: {err}")


def draw_pro_hud(frame, cached_boxes: list, telemetry: dict, status_banner: str):
    h, w, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    fresh_n = sum(1 for b in cached_boxes if not b[6])
    rotten_n = sum(1 for b in cached_boxes if b[6])
    total_n = fresh_n + rotten_n
    defect_pct = (rotten_n / total_n * 100) if total_n > 0 else 0.0

    line1 = f"FRESH: {fresh_n}   |   ROTTEN: {rotten_n}   |   BATCH DEFECT: {defect_pct:.0f}%"
    line1_color = (80, 80, 255) if rotten_n > 0 else (100, 235, 130)
    cv2.putText(frame, line1, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, line1_color, 2)

    line2 = (
        f"Zone: {telemetry['zone_id']}  |  Temp: {telemetry['temp_c']}C  |  "
        f"Ethylene: {telemetry['ethylene_ppm']}ppm  |  {status_banner}"
    )
    cv2.putText(frame, line2, (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 220, 225), 1)

    for (x1, y1, x2, y2, label, conf, is_rotten, _) in cached_boxes:
        color = (45, 45, 245) if is_rotten else (50, 210, 90)
        state = "ROTTEN" if is_rotten else "FRESH"
        tag = f"{state} {label.upper()} ({conf:.0%})"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        top_y = max(y1 - th - 10, 56)
        cv2.rectangle(frame, (x1, top_y), (x1 + tw + 10, top_y + th + 10), color, -1)
        cv2.putText(frame, tag, (x1 + 5, top_y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


def run_edge_monitor(video_source=0):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH), task="detect")
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_alert_time = 0.0
    frame_idx = 0
    cached_boxes = []
    current_telemetry = get_simulated_sensor_data(has_spoilage=False)
    status_banner = "STATUS: MONITORING"

    window_name = "Cold-Chain Spoilage Auditor | Press Q to Quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 640)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame_area = frame.shape[0] * frame.shape[1]

        if frame_idx % 4 == 0:
            results = model.predict(frame, imgsz=640, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
            new_boxes = []
            detected_labels = []

            for box in results.boxes:
                cls_id = int(box.cls[0])
                raw_label = model.names[cls_id]
                conf = float(box.conf[0])

                if raw_label not in TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w_box, h_box = (x2 - x1), (y2 - y1)
                if ((w_box * h_box) / frame_area) > MAX_BOX_SCREEN_RATIO:
                    continue

                label = refine_species_by_geometry(raw_label, w_box, h_box)
                crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
                is_rotten, rot_score = assess_crop_spoilage(crop, label)

                new_boxes.append((x1, y1, x2, y2, label, conf, is_rotten, rot_score))
                prefix = "rotten" if is_rotten else "fresh"
                detected_labels.append(f"{prefix}_{label} ({conf:.0%})")

            cached_boxes = new_boxes
            fresh_count = sum(1 for b in cached_boxes if not b[6])
            rotten_count = sum(1 for b in cached_boxes if b[6])
            total_items = fresh_count + rotten_count
            defect_ratio = (rotten_count / total_items) if total_items > 0 else 0.0

            if frame_idx % 40 == 0 or (rotten_count > 0 and current_telemetry["temp_c"] <= 8.0):
                current_telemetry = get_simulated_sensor_data(has_spoilage=(rotten_count > 0))

            now = time.time()
            if defect_ratio > DEFECT_ALERT_RATIO and (now - last_alert_time > COOLDOWN_SECONDS):
                last_alert_time = now
                status_banner = "STATUS: SPOILAGE ALERT -> LOGGED"

                snapshot = frame.copy()
                draw_pro_hud(snapshot, cached_boxes, current_telemetry, status_banner)

                payload = {
                    "fresh_count": fresh_count,
                    "rotten_count": rotten_count,
                    "defect_ratio": round(defect_ratio, 3),
                    "detected_items": detected_labels,
                    "telemetry": current_telemetry,
                    "image_base64": encode_frame_base64(snapshot),
                }

                threading.Thread(target=send_audit_async, args=(payload,), daemon=True).start()
            elif now - last_alert_time > 4:
                status_banner = "STATUS: SPOILAGE DETECTED" if rotten_count > 0 else "STATUS: HEALTHY"

        draw_pro_hud(frame, cached_boxes, current_telemetry, status_banner)
        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_edge_monitor(video_source=0)
