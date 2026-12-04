import base64
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    from backend.image_prep import prepare_image
except ImportError:
    from image_prep import prepare_image

load_dotenv()

app = FastAPI(
    title="Cold-Chain & Perishable Spoilage Auditor API",
    description="Multimodal reasoning backend combining Edge YOLO detections with IoT telemetry.",
    version="1.0.0",
)

DB_PATH = Path("backend/spoilage_audits.db")
EVIDENCE_DIR = Path("backend/evidence")
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


class AuditRequest(BaseModel):
    fresh_count: int
    rotten_count: int
    defect_ratio: float
    detected_items: list[str]
    telemetry: dict[str, Any]
    image_base64: str


class SpoilageDecision(BaseModel):
    severity_score: int = Field(description="Spoilage severity from 1 (minor) to 10 (critical).")
    estimated_days_remaining: int = Field(description="Estimated shelf-life remaining in days (0 to 14).")
    contagion_risk: str = Field(description="Risk of mold/ethylene spreading to healthy produce: Low, Medium, or High.")
    recommended_action: str = Field(description="Concrete logistics action: e.g., Continue Cold Transit, Reroute to Local Discount Market, or Quarantine & Discard.")
    root_cause_analysis: str = Field(description="2-sentence explanation linking visual defects with temperature, humidity, and ethylene logs.")


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                zone_id TEXT,
                fresh_count INTEGER,
                rotten_count INTEGER,
                defect_ratio REAL,
                temp_c REAL,
                humidity_pct REAL,
                ethylene_ppm REAL,
                severity_score INTEGER,
                days_remaining INTEGER,
                contagion_risk TEXT,
                recommended_action TEXT,
                root_cause_analysis TEXT,
                image_path TEXT
            )
        """)
        conn.commit()


init_db()


def analyze_with_gemini(image_bytes: bytes, req: AuditRequest) -> SpoilageDecision:
    api_key = os.getenv("GEMINI_API_KEY")
    telemetry = req.telemetry or {}
    high_defect = req.defect_ratio > 0.2

    fallback_decision = SpoilageDecision(
        severity_score=8 if high_defect else 6,
        estimated_days_remaining=1 if high_defect else 2,
        contagion_risk="High" if telemetry.get("ethylene_ppm", 0) > 15 else "Medium",
        recommended_action="Reroute Immediately to Local Discount / Processing Channel",
        root_cause_analysis=(
            f"Visual inspection flagged {req.rotten_count} spoiled items "
            f"({req.defect_ratio:.0%} batch defect) combined with "
            f"{telemetry.get('temp_c')}C thermal excursion and "
            f"{telemetry.get('ethylene_ppm')} ppm ethylene buildup."
        ),
    )

    if not api_key:
        return fallback_decision

    client = genai.Client(api_key=api_key)

    prompt = f"""
    You are an expert Cold-Chain Food Quality & Supply Chain Logistics Auditor.
    Analyze the attached warehouse/truck camera frame (green boxes = fresh, red boxes = spoiled)
    alongside the live IoT cold-chain sensor telemetry below:

    - Visual Counts: {req.fresh_count} fresh, {req.rotten_count} rotten ({req.defect_ratio:.1%} defect ratio)
    - Detected Items: {', '.join(req.detected_items)}
    - Cold-Chain Telemetry: {json.dumps(telemetry)}

    Evaluate the visual mold/bruising severity AND thermal/ethylene exposure to determine shelf life,
    contagion risk to surrounding crates, and the optimal supply-chain rerouting action.
    """

    last_exc: Exception | None = None
    for _ in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3-flash-preview",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SpoilageDecision,
                    temperature=0.2,
                ),
            )
            return SpoilageDecision.model_validate_json(response.text)
        except Exception as exc:
            last_exc = exc
            time.sleep(0.5)

    print(f"[GEMINI FALLBACK TRIGGERED]: {last_exc}")
    return fallback_decision


@app.get("/health")
def health_check():
    return {"status": "online", "service": "cold-chain-spoilage-auditor"}


@app.post("/api/audit")
def create_audit(req: AuditRequest):
    try:
        raw_bytes = base64.b64decode(req.image_base64)
        image_bytes = prepare_image(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid Base64 image payload") from exc

    ts = datetime.now(timezone.utc)
    filename = f"audit_{ts.strftime('%Y%m%d_%H%M%S')}.jpg"
    image_path = EVIDENCE_DIR / filename
    image_path.write_bytes(image_bytes)

    decision = analyze_with_gemini(image_bytes, req)

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO audits (
                timestamp, zone_id, fresh_count, rotten_count, defect_ratio,
                temp_c, humidity_pct, ethylene_ppm, severity_score,
                days_remaining, contagion_risk, recommended_action,
                root_cause_analysis, image_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts.isoformat(),
                req.telemetry.get("zone_id", "UNKNOWN"),
                req.fresh_count,
                req.rotten_count,
                req.defect_ratio,
                req.telemetry.get("temp_c"),
                req.telemetry.get("humidity_pct"),
                req.telemetry.get("ethylene_ppm"),
                decision.severity_score,
                decision.estimated_days_remaining,
                decision.contagion_risk,
                decision.recommended_action,
                decision.root_cause_analysis,
                str(image_path),
            ),
        )
        audit_id = cursor.lastrowid
        conn.commit()

    return {"audit_id": audit_id, "decision": decision.model_dump()}


@app.get("/api/audits")
def list_audits(limit: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM audits ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]
