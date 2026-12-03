# 🍎 Automated Cold-Chain & Perishable Spoilage Auditor

An end-to-end **Edge Computer Vision + Multimodal AI** system that inspects perishable produce in real time, fuses visual defect ratios with cold-chain IoT sensor telemetry (temperature, humidity, ethylene gas), and triggers automated supply-chain rerouting decisions before spoilage spreads.

---

## 🏗️ System Architecture

```text
[Live Camera / Video] ---> [YOLOv11-nano ONNX (Edge)] ---> Defect > 5% or Temp > 8°C?
                                                                  | (Gatekeeper Trigger)
                                                                  v
[Streamlit Dashboard] <--- [SQLite Evidence Store] <--- [FastAPI + Gemini Multimodal Brain]
```

### Why Hybrid Edge-to-Cloud?
* **Fast Local Perception (`edge_vision/detector.py`):** Runs a fine-tuned `YOLOv11n` model exported to **ONNX** (~10 MB) on standard CPUs at real-time frame rates with zero cloud cost.
* **Smart Gatekeeper Debouncing:** Filters healthy frames locally and triggers cloud multimodal reasoning only when spoilage crosses thresholds (with a 10s cooldown), cutting API costs by ~95%.
* **Structured Multimodal Reasoning (`backend/main.py`):** Uses **FastAPI + Pydantic Schemas** with Gemini to evaluate visual mold/bruising alongside thermal and ethylene exposure, returning deterministic JSON actions (`severity_score`, `days_remaining`, `contagion_risk`, `recommended_action`).

---

## 🚀 Quickstart (Local Execution)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_google_ai_studio_key
```

### 3. Place Your Trained ONNX Weights
Place your exported `best.onnx` model inside `edge_vision/best.onnx`.

### 4. Launch the 3-Service Pipeline
Open three terminals in the project root:
* **Terminal 1 (FastAPI Reasoning Backend):**
  ```bash
  uvicorn backend.main:app --reload
  ```
* **Terminal 2 (Streamlit Operator Dashboard):**
  ```bash
  streamlit run frontend/app.py
  ```
* **Terminal 3 (Edge Webcam / Video Monitor):**
  ```bash
  python edge_vision/detector.py
  ```

---

## 🐳 Docker Deployment (Backend + Dashboard)
```bash
docker-compose up --build
```
* **API Docs:** `http://localhost:8000/docs`
* **Operator Dashboard:** `http://localhost:8501`
