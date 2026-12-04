import base64
import random
import time
from pathlib import Path
import cv2
import numpy as np
import requests
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = Path("edge_vision/best.onnx")
BACKEND_URL = "http://localhost:8000/api/audit"
CONFIDENCE_THRESHOLD = 0.72
MAX_BOX_SCREEN_RATIO = 0.35
SPOILAGE_PIXEL_THRESHOLD = 0.22  # >22% dark/brown/moldy pixels inside fruit crop = ROTTEN
DEFECT_ALERT_RATIO = 0.05        # Trigger Gemini if >5% of fruits in frame are spoiled
COOLDOWN_SECONDS = 12
TARGET_CLASSES = {"apple", "banana", "orange"}


def assess_crop_spoilage(crop_bgr: np.ndarray) -> tuple[bool, float]:
    """
    Analyzes a cropped fruit region in HSV color space to detect dark brown/black bruising,
    necrotic spots, or dull gray/green mold vs. vibrant healthy fruit skin.
    Returns (is_rotten, spoilage_score).
    """
    if crop_bgr.size == 0:
        return False, 0.0

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Dark brown / black rot & necrotic spots (low brightness Value, low-to-mid Saturation)
    dark_rot_mask = cv2.inRange(hsv, (0, 20, 15), (30, 255, 85))
    # Dull gray/green fungal mold (very low saturation, medium brightness)
    mold_mask = cv2.inRange(hsv, (25, 10, 40), (95, 75, 160))

    combined_defect = cv2.bitwise_or(dark_rot_mask, mold_mask)
    defect_ratio = float(np.count_nonzero(combined_defect)) / float(crop_bgr.shape[0] * crop_bgr.shape[1])
    return (defect_ratio >= SPOILAGE_PIXEL_THRESHOLD), round(defect_ratio, 2)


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
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode("utf-8")


def draw_pro_hud(frame, cached_boxes: list, telemetry: dict, status_banner: str):
    """Renders sleek bounding boxes + semi-transparent telemetry HUD with zero flicker."""
    h, w, _ = frame.shape

    # Semi-transparent top header bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    fresh_n = sum(1 for b in cached_boxes if not b[6])
    rotten_n = sum(1 for b in cached_boxes if b[6])
    total_n = fresh_n + rotten_n
    defect_pct = (rotten_n / total_n * 100) if total_n > 0 else 0.0

    # Top line: Produce Health Counts
    line1 = f"FRESH: {fresh_n}   |   ROTTEN: {rotten_n}   |   BATCH DEFECT: {defect_pct:.0f}%"
    line1_color = (80, 80, 255) if rotten_n > 0 else (100, 235, 130)
    cv2.putText(frame, line1, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, line1_color, 2)

    # Second line: Cold-Chain Sensor Telemetry + AI Status
    line2 = (
        f"Zone: {telemetry['zone_id']}  |  Temp: {telemetry['temp_c']}C  |  "
        f"Ethylene: {telemetry['ethylene_ppm']}ppm  |  {status_banner}"
    )
    cv2.putText(frame, line2, (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 220, 225), 1)

    # Draw color-coded bounding boxes (Green = FRESH, Red = ROTTEN)
    for (x1, y1, x2, y2, label, conf, is_rotten, rot_score) in cached_boxes:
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

    # Set clean 1280x720 HD window resolution if supported by webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_alert_time = 0.0
    frame_idx = 0
    cached_boxes = []
    current_telemetry = get_simulated_sensor_data(has_spoilage=False)
    status_banner = "STATUS: MONITORING"

    window_name = "Cold-Chain Spoilage Auditor | Press Q to Quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1024, 600)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame_area = frame.shape[0] * frame.shape[1]

        if frame_idx % 3 == 0:
            results = model.predict(frame, imgsz=640, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
            new_boxes = []
            detected_labels = []

            for box in results.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                conf = float(box.conf[0])

                if label not in TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_area = (x2 - x1) * (y2 - y1)
                if (box_area / frame_area) > MAX_BOX_SCREEN_RATIO:
                    continue

                # Stage 2: Analyze inner crop for rot/mold/browning
                crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
                is_rotten, rot_score = assess_crop_spoilage(crop)

                new_boxes.append((x1, y1, x2, y2, label, conf, is_rotten, rot_score))
                prefix = "rotten" if is_rotten else "fresh"
                detected_labels.append(f"{prefix}_{label} ({conf:.0%})")

            cached_boxes = new_boxes
            fresh_count = sum(1 for b in cached_boxes if not b[6])
            rotten_count = sum(1 for b in cached_boxes if b[6])
            total_items = fresh_count + rotten_count
            defect_ratio = (rotten_count / total_items) if total_items > 0 else 0.0

            if frame_idx % 30 == 0 or (rotten_count > 0 and current_telemetry["temp_c"] <= 8.0):
                current_telemetry = get_simulated_sensor_data(has_spoilage=(rotten_count > 0))

            now = time.time()
            if defect_ratio > DEFECT_ALERT_RATIO and (now - last_alert_time > COOLDOWN_SECONDS):
                last_alert_time = now
                status_banner = "STATUS: SPOILAGE ALERT -> SENT TO AI"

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

                try:
                    resp = requests.post(BACKEND_URL, json=payload, timeout=15)
                    print("\n[SPOILAGE AUDIT LOGGED]:", resp.json())
                except requests.exceptions.RequestException as err:
                    print(f"\n[BACKEND OFFLINE]: {err}")
            elif now - last_alert_time > 5:
                status_banner = "STATUS: SPOILAGE DETECTED" if rotten_count > 0 else "STATUS: HEALTHY"

        draw_pro_hud(frame, cached_boxes, current_telemetry, status_banner)
        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_edge_monitor(video_source=0)
