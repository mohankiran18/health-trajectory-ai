"""FastAPI route for PDF report generation.

POST /generate_report
- Accepts the exact analysis results displayed on the Analyze page
- Generates AI-powered insights via Gemini (with fallback)
- Returns a professional PDF as a streaming download
"""

import datetime
import logging

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
import io

from backend.app.report_schemas import ReportRequest
from backend.app.services.report_gemini import generate_report_insights
from backend.app.services.pdf_generator import generate_pdf
from backend.app.services.logger import get_logger, log_event

log = get_logger(__name__)

router = APIRouter()


@router.post("/generate_report", tags=["report"])
async def generate_report_route(req: ReportRequest):
    """
    Generate a PDF analysis report from real ML pipeline outputs.

    The request body must contain the exact AnomalyResult data already
    displayed on the Analyze page — ensuring PDF and UI always match.
    """
    log_event(log, "Report generation started", metrics={
        "dataset_id": req.dataset_id,
        "risk_level": req.risk_level,
        "cluster_id": req.cluster_id,
        "anomaly_score": req.anomaly_score,
        "window_size": len(req.window_data),
    })

    try:
        # Step 1: Generate AI insights from real data (async-safe)
        insights = await generate_report_insights(req)

        log_event(log, "AI insights generated", metrics={
            "has_executive": bool(insights.executive_summary),
            "has_cluster_interp": bool(insights.cluster_interpretation),
            "recommendations_count": len(insights.recommendations),
        })

        # Step 2: Generate PDF (CPU-bound, run in threadpool)
        pdf_bytes = await run_in_threadpool(generate_pdf, req, insights)

        log_event(log, "PDF generated successfully", metrics={
            "pdf_size_kb": round(len(pdf_bytes) / 1024, 1),
        })

        # Step 3: Return as downloadable PDF
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_tag = req.dataset_id or "analysis"
        filename = f"HealthTraj_Report_{dataset_tag}_{timestamp}.pdf"

        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(pdf_bytes)),
            },
        )

    except Exception as exc:
        log.exception("Report generation failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate report: {str(exc)}",
        )
