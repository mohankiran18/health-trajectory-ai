import os
from typing import Dict, Any, Optional
import google.generativeai as genai
from functools import lru_cache
import time
from backend.app.services.logger import get_logger, log_event

log = get_logger(__name__)

# Initialize Gemini API
_api_key = os.getenv("GEMINI_API_KEY")
_genai_configured = False

if _api_key:
    genai.configure(api_key=_api_key)
    _genai_configured = True
else:
    log.warning("GEMINI_API_KEY is not set. Gemini AI insights will use fallback logic.")

# We use lru_cache to cache identical prompts and avoid redundant API calls
@lru_cache(maxsize=100)
def _generate_content_cached(prompt: str) -> Optional[str]:
    if not _genai_configured:
        return None
    
    max_retries = 3
    backoff = 1
    
    for attempt in range(max_retries):
        try:
            start_time = time.time()
            model = genai.GenerativeModel("gemini-pro")
            # Enforce 5 second timeout if genai supports it, but requests are blocked under the hood. 
            # The python SDK relies on transport configuration.
            # We'll just time the call and log it.
            response = model.generate_content(prompt)
            latency = time.time() - start_time
            log_event(log, "Gemini API call successful", metrics={"latency_ms": latency * 1000, "attempt": attempt})
            return response.text
        except Exception as e:
            log_event(log, f"Gemini API error on attempt {attempt}: {e}", level=40, metrics={"error": str(e), "attempt": attempt})
            if attempt < max_retries - 1:
                time.sleep(backoff)
                backoff *= 2
    
    log_event(log, "Gemini API failed after retries", level=40)
    return None

def explain_cluster(cluster_id: int, cluster_stats: Dict[str, Any]) -> Dict[str, str]:
    """
    Generate a human-readable explanation for a cluster.
    """
    prompt = f"""
    You are a health trajectory AI assistant.
    Analyze the following cluster statistics for a group of users and provide:
    1. A short, human-readable label for this behavior (e.g., "Active Lifestyle", "Irregular Sleep").
    2. A brief behavior summary (1-2 sentences).
    
    Cluster ID: {cluster_id}
    Statistics: {cluster_stats}
    
    Format output exactly like this:
    Label: [Your Label]
    Summary: [Your Summary]
    """
    
    response_text = _generate_content_cached(prompt)
    
    if response_text:
        try:
            lines = response_text.strip().split('\n')
            label = lines[0].replace("Label:", "").strip()
            summary = lines[1].replace("Summary:", "").strip()
            if len(label) > 0 and len(summary) > 0:
                return {"label": label, "summary": summary}
            else:
                log_event(log, "Gemini schema validation failed: empty label/summary", level=30)
        except Exception as e:
            log_event(log, f"Gemini parse error: {e}", level=30)
            
    # Fallback logic if API fails or parsing fails
    log_event(log, "Triggering Gemini fallback for cluster explanation", level=30)
    return _fallback_cluster_explanation(cluster_stats)

def explain_anomaly(anomaly_score: float, features: Dict[str, Any], risk_level: str) -> Dict[str, str]:
    """
    Generate a human-readable explanation for an anomaly.
    """
    prompt = f"""
    You are a health trajectory AI assistant.
    A user's health metrics have been flagged as an anomaly.
    Risk Level: {risk_level} (Score: {anomaly_score})
    Metrics: {features}
    
    Provide:
    1. A brief behavior summary explaining why this is anomalous.
    2. One clear, actionable recommendation for the user.
    
    Format output exactly like this:
    Summary: [Your Summary]
    Recommendation: [Your Recommendation]
    """
    
    response_text = _generate_content_cached(prompt)
    
    if response_text:
        try:
            lines = response_text.strip().split('\n')
            summary = lines[0].replace("Summary:", "").strip()
            recommendation = lines[1].replace("Recommendation:", "").strip()
            if len(summary) > 0 and len(recommendation) > 0:
                return {"summary": summary, "recommendation": recommendation}
            else:
                log_event(log, "Gemini schema validation failed for anomaly", level=30)
        except Exception as e:
            log_event(log, f"Gemini parse error for anomaly: {e}", level=30)
            
    # Fallback logic if API fails
    log_event(log, "Triggering Gemini fallback for anomaly explanation", level=30)
    return _fallback_anomaly_explanation(anomaly_score, risk_level)

def _fallback_cluster_explanation(cluster_stats: Dict[str, Any]) -> Dict[str, str]:
    avg_steps = cluster_stats.get("avg_steps", 0)
    avg_sleep = cluster_stats.get("avg_sleep", 0)
    
    if avg_steps > 8000 and avg_sleep > 360:
        label = "Active & Rested"
        summary = "Users with high activity levels and consistent sleep."
    elif avg_steps < 5000:
        label = "Sedentary"
        summary = "Users with lower than average physical activity."
    elif avg_sleep < 300:
        label = "Sleep Deprived"
        summary = "Users showing significantly lower sleep duration."
    else:
        label = "Average Lifestyle"
        summary = "Users displaying typical, moderate health behaviors."
        
    return {"label": label, "summary": summary}

def _fallback_anomaly_explanation(anomaly_score: float, risk_level: str) -> Dict[str, str]:
    if risk_level == "HIGH":
        return {
            "summary": "Severe deviation from normal health patterns detected.",
            "recommendation": "Please consult a healthcare professional or review your recent activities."
        }
    elif risk_level == "MEDIUM":
        return {
            "summary": "Moderate irregular behaviors observed in sleep or activity.",
            "recommendation": "Try to re-establish a consistent daily routine."
        }
    else:
        return {
            "summary": "Minor fluctuations in daily metrics.",
            "recommendation": "Monitor your routine to ensure consistency."
        }
