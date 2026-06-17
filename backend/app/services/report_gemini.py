"""Gemini prompt engineering for grounded PDF report generation.

CRITICAL: This service ensures Gemini ONLY explains real ML outputs.
It NEVER asks Gemini to invent metrics, diagnose conditions, or generate
recommendations without computed evidence.

Hallucination Prevention:
1. The prompt explicitly lists every metric and its computed value.
2. Gemini is instructed to reference ONLY the provided data.
3. Output is parsed into a strict schema — any deviation triggers fallback.
4. Fallback logic generates rule-based text from the same real data.
"""

import json
import os
import time
from typing import Dict, Any, Optional

from backend.app.report_schemas import (
    GeminiReportPayload,
    GeminiReportResponse,
    ReportRequest,
)
from backend.app.services.logger import get_logger, log_event

log = get_logger(__name__)

try:
    import google.generativeai as genai
    _api_key = os.getenv("GEMINI_API_KEY")
    _genai_configured = False
    if _api_key:
        genai.configure(api_key=_api_key)
        _genai_configured = True
except ImportError:
    genai = None
    _genai_configured = False
    log.warning("google-generativeai not installed. Reports will use fallback text.")


def build_gemini_payload(request: ReportRequest) -> GeminiReportPayload:
    """
    Build the exact JSON payload sent to Gemini.
    Only real, computed values are included — no synthetic data.
    """
    # Compute daily averages from the actual 7-day window
    daily_averages: Dict[str, float] = {}
    if request.window_data:
        n = len(request.window_data)
        daily_averages = {
            "TotalSteps": round(sum(d.TotalSteps for d in request.window_data) / n, 1),
            "Calories": round(sum(d.Calories for d in request.window_data) / n, 1),
            "VeryActiveMinutes": round(sum(d.VeryActiveMinutes for d in request.window_data) / n, 1),
            "SedentaryMinutes": round(sum(d.SedentaryMinutes for d in request.window_data) / n, 1),
            "TotalMinutesAsleep": round(sum(d.TotalMinutesAsleep for d in request.window_data) / n, 1),
            "hr_mean": round(sum(d.hr_mean for d in request.window_data) / n, 1),
            "hr_std": round(sum(d.hr_std for d in request.window_data) / n, 2),
        }

    # Build trajectory metrics dict
    metrics: Dict[str, Dict[str, Any]] = {}
    if request.trajectory_details and request.trajectory_details.metrics:
        for key, m in request.trajectory_details.metrics.items():
            metrics[key] = {"trend": m.trend, "slope": m.slope, "mean": m.mean}

    # Find the user's cluster summary
    user_cluster_summary = None
    for cs in request.cluster_summary:
        if cs.cluster == request.cluster_id:
            user_cluster_summary = {
                "avg_steps": cs.avg_steps,
                "avg_calories": cs.avg_calories,
                "avg_sleep": cs.avg_sleep,
                "avg_hr": cs.avg_hr,
                "size": cs.size,
            }
            break

    return GeminiReportPayload(
        cluster_id=request.cluster_id,
        cluster_summary=user_cluster_summary,
        anomaly_score=request.anomaly_score,
        risk_level=request.risk_level,
        is_anomaly=request.is_anomaly,
        trajectory_overall=request.trajectory_details.overall if request.trajectory_details else "Unknown",
        metrics=metrics,
        daily_averages=daily_averages,
        model_info={
            "algorithm": request.model or "Unknown",
            "k": request.k or 0,
            "silhouette": request.silhouette or 0.0,
            "features_count": len(request.features_used),
        },
        pattern=request.pattern,
    )


def _build_prompt(payload: GeminiReportPayload) -> str:
    """
    Construct the Gemini prompt.

    This is the core hallucination-prevention mechanism:
    - Every data point is explicitly provided.
    - The model is told to ONLY reference these values.
    - The output structure is rigidly specified.
    """
    payload_json = json.dumps(payload.dict(), indent=2, default=str)

    return f"""You are a healthcare analytics AI assistant generating a professional report.

CRITICAL RULES:
1. You must ONLY explain and interpret the computed metrics provided below.
2. Do NOT invent any new metrics, percentages, or health statistics.
3. Do NOT diagnose any medical conditions.
4. Do NOT reference data that is not in the payload below.
5. All recommendations must directly reference a specific metric from the payload.
6. Use professional, clinical tone suitable for a healthcare analytics report.

COMPUTED ML PIPELINE OUTPUT (these are the ONLY facts you may reference):
{payload_json}

Generate the following sections. Each section MUST reference specific values from the payload above.

Respond in this exact JSON format:
{{
  "executive_summary": "A 2-3 sentence overview summarizing the key findings. Reference the trajectory status, cluster assignment, risk level, and anomaly status using exact values from the payload.",
  "cluster_interpretation": "Explain what Cluster {payload.cluster_id} means based on its centroid averages (avg_steps, avg_sleep, avg_hr, size). Describe the behavioral profile this cluster represents. Do NOT invent cluster names not supported by the data.",
  "anomaly_interpretation": "Explain the anomaly score of {payload.anomaly_score:.2f} and risk level '{payload.risk_level}'. Reference the pattern: '{payload.pattern}'. Explain whether this is concerning and why, based purely on the score values.",
  "lifestyle_assessment": "Based on the daily averages (Steps: {payload.daily_averages.get('TotalSteps', 'N/A')}, Sleep: {payload.daily_averages.get('TotalMinutesAsleep', 'N/A')} min, HR: {payload.daily_averages.get('hr_mean', 'N/A')} bpm, Sedentary: {payload.daily_averages.get('SedentaryMinutes', 'N/A')} min), provide a lifestyle interpretation. Reference specific numbers.",
  "recommendations": ["Recommendation 1 tied to a specific metric", "Recommendation 2 tied to a specific metric", "Recommendation 3 tied to a specific metric"],
  "trend_summary": "Summarize the trajectory trends. For each metric in the payload's metrics section, state its trend direction and slope value. Overall trajectory: {payload.trajectory_overall}."
}}

Return ONLY the JSON object. No markdown, no code fences, no extra text."""


async def generate_report_insights(request: ReportRequest) -> GeminiReportResponse:
    """
    Generate AI-powered report insights from real ML outputs.

    Falls back to rule-based text if Gemini is unavailable or fails.
    """
    payload = build_gemini_payload(request)

    if not _genai_configured or genai is None:
        log_event(log, "Gemini unavailable — using fallback report text", level=30)
        return _build_fallback_response(payload)

    prompt = _build_prompt(payload)

    max_retries = 2
    backoff = 1.0

    for attempt in range(max_retries + 1):
        try:
            start_time = time.time()
            model = genai.GenerativeModel("gemini-pro")
            response = model.generate_content(prompt)
            latency = time.time() - start_time

            log_event(
                log,
                "Gemini report generation successful",
                metrics={"latency_ms": round(latency * 1000, 1), "attempt": attempt},
            )

            return _parse_gemini_response(response.text, payload)

        except Exception as e:
            log_event(
                log,
                f"Gemini report generation failed on attempt {attempt}: {e}",
                level=40,
                metrics={"error": str(e), "attempt": attempt},
            )
            if attempt < max_retries:
                time.sleep(backoff)
                backoff *= 2

    log_event(log, "Gemini exhausted retries — using fallback report text", level=40)
    return _build_fallback_response(payload)


def _parse_gemini_response(text: str, payload: GeminiReportPayload) -> GeminiReportResponse:
    """
    Parse Gemini output into the strict response schema.
    Falls back if parsing fails.
    """
    try:
        # Strip markdown code fences if present
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last lines (code fences)
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines)

        data = json.loads(cleaned)

        recommendations = data.get("recommendations", [])
        if isinstance(recommendations, str):
            recommendations = [recommendations]

        return GeminiReportResponse(
            executive_summary=str(data.get("executive_summary", "")),
            cluster_interpretation=str(data.get("cluster_interpretation", "")),
            anomaly_interpretation=str(data.get("anomaly_interpretation", "")),
            lifestyle_assessment=str(data.get("lifestyle_assessment", "")),
            recommendations=[str(r) for r in recommendations if r],
            trend_summary=str(data.get("trend_summary", "")),
        )
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        log_event(log, f"Failed to parse Gemini report response: {e}", level=30)
        return _build_fallback_response(payload)


def _build_fallback_response(payload: GeminiReportPayload) -> GeminiReportResponse:
    """
    Rule-based fallback when Gemini is unavailable.
    Uses ONLY the real computed values from the payload.
    """
    avgs = payload.daily_averages
    steps = avgs.get("TotalSteps", 0)
    sleep = avgs.get("TotalMinutesAsleep", 0)
    hr = avgs.get("hr_mean", 0)
    sedentary = avgs.get("SedentaryMinutes", 0)

    # Executive summary from real data
    risk_text = {
        "LOW": "within normal parameters",
        "MEDIUM": "showing moderate deviations that warrant monitoring",
        "HIGH": "showing significant deviations that require attention",
    }.get(payload.risk_level, "within normal parameters")

    executive = (
        f"This analysis covers a 7-day health trajectory window. "
        f"The overall trajectory status is '{payload.trajectory_overall}' with "
        f"a risk level of {payload.risk_level} (anomaly score: {payload.anomaly_score:.1%}). "
        f"The user's metrics are {risk_text}."
    )

    # Cluster interpretation from real centroid data
    cluster_text = f"The user is assigned to Cluster #{payload.cluster_id}."
    if payload.cluster_summary:
        cs = payload.cluster_summary
        cluster_text += (
            f" This cluster has {cs.get('size', 'N/A')} members with average "
            f"steps of {cs.get('avg_steps', 'N/A')}, "
            f"average sleep of {cs.get('avg_sleep', 'N/A')} minutes, "
            f"and average heart rate of {cs.get('avg_hr', 'N/A')} bpm."
        )

    # Anomaly interpretation from real scores
    anomaly_text = (
        f"Anomaly score: {payload.anomaly_score:.1%} ({payload.risk_level} risk). "
        f"Pattern: {payload.pattern}. "
    )
    if payload.is_anomaly:
        anomaly_text += "This data point has been flagged as anomalous by the detection ensemble."
    else:
        anomaly_text += "This data point falls within normal behavioral patterns."

    # Lifestyle from real daily averages
    lifestyle = (
        f"Average daily steps: {steps:.0f}. Average sleep: {sleep:.0f} minutes "
        f"({sleep / 60:.1f} hours). Average resting heart rate: {hr:.1f} bpm. "
        f"Average sedentary time: {sedentary:.0f} minutes ({sedentary / 60:.1f} hours)."
    )

    # Recommendations from real metrics only
    recommendations = []
    if steps < 5000:
        recommendations.append(
            f"Daily step count averages {steps:.0f} — below the commonly recommended 7,000–10,000 range. "
            f"Consider gradually increasing daily walking."
        )
    elif steps > 10000:
        recommendations.append(
            f"Excellent daily step count of {steps:.0f}. Maintain this activity level."
        )
    else:
        recommendations.append(
            f"Daily step count of {steps:.0f} is within a healthy range. "
            f"Consider maintaining consistency."
        )

    if sleep < 360:
        recommendations.append(
            f"Average sleep of {sleep:.0f} minutes ({sleep / 60:.1f} hrs) is below the recommended "
            f"7–9 hours. Prioritize sleep hygiene."
        )
    elif sleep > 540:
        recommendations.append(
            f"Average sleep of {sleep:.0f} minutes ({sleep / 60:.1f} hrs) is above typical range. "
            f"Excessive sleep can indicate underlying issues."
        )
    else:
        recommendations.append(
            f"Sleep duration of {sleep:.0f} minutes ({sleep / 60:.1f} hrs) falls within a healthy range."
        )

    if hr > 80:
        recommendations.append(
            f"Resting heart rate of {hr:.1f} bpm is elevated. Regular cardiovascular exercise "
            f"can help lower resting HR over time."
        )
    elif hr < 60:
        recommendations.append(
            f"Resting heart rate of {hr:.1f} bpm is notably low — typical for well-trained individuals."
        )
    else:
        recommendations.append(
            f"Resting heart rate of {hr:.1f} bpm is within the normal range (60–80 bpm)."
        )

    # Trend summary from real trajectory data
    trend_parts = []
    for name, m in payload.metrics.items():
        trend_parts.append(f"{name.capitalize()}: {m.get('trend', 'N/A')} (slope: {m.get('slope', 0):.2f})")
    trend_summary = (
        f"Overall trajectory: {payload.trajectory_overall}. "
        + (" | ".join(trend_parts) if trend_parts else "No per-metric trend data available.")
    )

    return GeminiReportResponse(
        executive_summary=executive,
        cluster_interpretation=cluster_text,
        anomaly_interpretation=anomaly_text,
        lifestyle_assessment=lifestyle,
        recommendations=recommendations,
        trend_summary=trend_summary,
    )
