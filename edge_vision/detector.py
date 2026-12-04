import base64
import random
import time
from pathlib import Path
import cv2
import requests
from ultralytics import YOLO

MODEL_PATH = Path("edge_vision/best.onnx")
BACKEND_URL = "http://127.0.0"
TEMP_THRESHOLD_C = 8.0
COOLDOWN_SECONDS = 12
TARGET_CLASSES = {"apple", "banana", "orange"}


def get_simulated_sensor_data(simulate_anomaly: bool) -> dict:
    if simulate_anomaly:
        return {
            "zone_id": "COLD-TRUCK-04",
            "temp_c": round(random.uniform(8.5, 14.0), 1),
            "humidity_pct": round(random.uniform(91.0, 98.0), 1),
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
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode("utf-8")


def run_edge_monitor(video_source=0):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Move downloaded best.onnx into edge_vision/ first!"
        )

    print("Loading trained ONNX vision model (97.5% mAP50)...")
    model = YOLO(str(MODEL_PATH), task="detect")

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    last_alert_time = 0.0
    frame_idx = 0
    print("Edge Monitor running! Hold an apple, banana, or orange to camera. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 3 != 0:
            cv2.imshow("Cold-Chain Edge Auditor (Press Q to Quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        results = model.predict(frame, imgsz=640, conf=0.45, verbose=False)[0]

        item_count = 0
        detected_labels = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])

            if label not in TARGET_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            item_count += 1
            detected_labels.append(f"{label} ({conf:.0%})")

            color = (255, 180, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, f"{label} {conf:.2f}", (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        telemetry = get_simulated_sensor_data(simulate_anomaly=(item_count > 0))

        hud_text = f"Detected Produce: {item_count} | Truck Temp: {telemetry['temp_c']}C | Ethylene: {telemetry['ethylene_ppm']}ppm"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(frame, hud_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        now = time.time()
        if item_count > 0 and telemetry["temp_c"] > TEMP_THRESHOLD_C and (now - last_alert_time > COOLDOWN_SECONDS):
            last_alert_time = now
            print(f"\n[ALERT TRIGGERED] Items={detected_labels}, Temp={telemetry['temp_c']}C -> Sending to Multimodal Brain...")

            payload = {
                "fresh_count": item_count,
                "rotten_count": 0,
                "defect_ratio": 0.0,
                "detected_items": detected_labels,
                "telemetry": telemetry,
                "image_base64": encode_frame_base64(frame),
            }

            try:
                resp = requests.post(BACKEND_URL, json=payload, timeout=15)
                print("[MULTIMODAL AI DECISION]:", resp.json())
            except requests.exceptions.RequestException as err:
                print(f"[BACKEND OFFLINE] Start FastAPI first: {err}")

        cv2.imshow("Cold-Chain Edge Auditor (Press Q to Quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_edge_monitor(video_source=0)
