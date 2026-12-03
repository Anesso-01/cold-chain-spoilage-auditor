import base64
import random
import time
from pathlib import Path
import cv2
import requests
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = Path("edge_vision/best.onnx")
BACKEND_URL = "http://127.0.0"
DEFECT_THRESHOLD = 0.05      # Trigger AI brain if > 5% of detected items are rotten
TEMP_THRESHOLD_C = 8.0       # Trigger AI brain if truck temp exceeds 8.0°C
COOLDOWN_SECONDS = 10        # Minimum seconds between cloud AI calls

# Whitelist the exact 6 valid classes from your Roboflow dataset
FRESH_CLASSES = {"freshapples", "freshbanana", "freshoranges"}
ROTTEN_CLASSES = {"rottenapples", "rottenbanana", "rottenoranges"}


def get_simulated_sensor_data(spoilage_detected: bool) -> dict:
    """Simulates live IoT cold-chain telemetry from a refrigerated truck/warehouse."""
    if spoilage_detected:
        return {
            "zone_id": "COLD-TRUCK-04",
            "temp_c": round(random.uniform(8.2, 13.5), 1),
            "humidity_pct": round(random.uniform(91.0, 97.5), 1),
            "transit_hours": random.randint(36, 72),
            "ethylene_ppm": round(random.uniform(18.0, 42.0), 1),
        }
    return {
        "zone_id": "COLD-TRUCK-04",
        "temp_c": round(random.uniform(2.0, 4.5), 1),
        "humidity_pct": round(random.uniform(85.0, 89.5), 1),
        "transit_hours": random.randint(4, 24),
        "ethylene_ppm": round(random.uniform(1.0, 3.8), 1),
    }


def encode_frame_base64(frame) -> str:
    """Compresses an OpenCV image frame into a JPEG Base64 string for JSON transport."""
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode("utf-8")


def run_edge_monitor(video_source=0):
    """
    Main real-time loop:
    1. Reads frames from webcam (0) or a video file path.
    2. Runs local YOLOv11 ONNX inference.
    3. Draws color-coded bounding boxes (Green = Fresh, Red = Rotten).
    4. Applies Gatekeeper rules to send anomalies to the FastAPI + Gemini backend.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Download best.onnx from Colab first!"
        )

    print("Loading lightweight ONNX vision model...")
    model = YOLO(str(MODEL_PATH), task="detect")

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    last_alert_time = 0.0
    frame_idx = 0
    print("Edge Monitor running! Press 'Q' in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        # Process every 3rd frame to keep CPU cool and FPS smooth
        if frame_idx % 3 != 0:
            cv2.imshow("Cold-Chain Edge Auditor (Press Q to Quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        # Run local ONNX inference (conf=0.45 filters out weak/uncertain guesses)
        results = model.predict(frame, imgsz=640, conf=0.45, verbose=False)[0]

        fresh_count = 0
        rotten_count = 0
        detected_labels = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])

            # Ignore noisy dataset classes ('0' or 'Bounding-Box')
            if label not in FRESH_CLASSES and label not in ROTTEN_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            is_rotten = label in ROTTEN_CLASSES

            if is_rotten:
                rotten_count += 1
                color = (0, 0, 255)      # BGR Red for spoiled
            else:
                fresh_count += 1
                color = (0, 200, 0)      # BGR Green for fresh

            detected_labels.append(f"{label} ({conf:.0%})")
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, f"{label} {conf:.2f}", (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
            )

        total_items = fresh_count + rotten_count
        defect_ratio = (rotten_count / total_items) if total_items > 0 else 0.0
        telemetry = get_simulated_sensor_data(spoilage_detected=(rotten_count > 0))

        # Overlay live HUD status bar on top of video
        hud_text = (
            f"Fresh: {fresh_count} | Rotten: {rotten_count} | "
            f"Defect: {defect_ratio:.0%} | Temp: {telemetry['temp_c']}C"
        )
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(frame, hud_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # --- GATEKEEPER TRIGGER ---
        now = time.time()
        anomaly_detected = (defect_ratio > DEFECT_THRESHOLD) or (telemetry["temp_c"] > TEMP_THRESHOLD_C)

        if anomaly_detected and total_items > 0 and (now - last_alert_time > COOLDOWN_SECONDS):
            last_alert_time = now
            print(f"\n[ALERT TRIGGERED] Defect={defect_ratio:.0%}, Temp={telemetry['temp_c']}C -> Sending to AI Brain...")

            payload = {
                "fresh_count": fresh_count,
                "rotten_count": rotten_count,
                "defect_ratio": round(defect_ratio, 3),
                "detected_items": detected_labels,
                "telemetry": telemetry,
                "image_base64": encode_frame_base64(frame),
            }

            try:
                resp = requests.post(BACKEND_URL, json=payload, timeout=15)
                print("[BACKEND RESPONSE]:", resp.json())
            except requests.exceptions.RequestException as err:
                print(f"[BACKEND OFFLINE] Could not reach FastAPI server yet: {err}")

        cv2.imshow("Cold-Chain Edge Auditor (Press Q to Quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # 0 = default laptop webcam. You can also pass a path like "test_fruits.mp4"
    run_edge_monitor(video_source=0)
