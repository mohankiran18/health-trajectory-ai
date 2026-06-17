import { useEffect, useRef, useMemo } from 'react'
import { Chart, registerables } from 'chart.js'
import { motion } from 'framer-motion'
import {
  generateClusterColors,
  getUniqueClusters,
  validateScatterData,
  clusterLabel,
  ANOMALY_STYLE,
} from '../utils/clusters'
import type { ScatterData } from '../utils/api'

Chart.register(...registerables)

/**
 * ClusterScatter — PCA / UMAP scatter plot for health trajectory clusters.
 *
 * - Dynamically derives cluster count from the data (works for any k).
 * - Generates colours deterministically via golden-angle HSL spacing.
 * - Renders anomalies as a separate visual layer.
 * - Validates data on every render and logs distribution to console.
 */
export default function ClusterScatter({
  data,
  title,
  highlightPoint,
}: {
  data: ScatterData | null
  title?: string
  highlightPoint?: { x: number; y: number }
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const chartRef = useRef<Chart | null>(null)

  // Validate once per data change
  const safeData = useMemo(() => validateScatterData(data), [data])

  useEffect(() => {
    if (!canvasRef.current || !safeData) return

    // Tear down previous chart instance to avoid stale renders
    chartRef.current?.destroy()

    // ── Derive clusters dynamically ─────────────────────────
    const uniqueIds = getUniqueClusters(safeData.labels)
    const colors = generateClusterColors(uniqueIds.length)

    // Build a fast lookup: clusterId → colour index
    const idToColorIdx = new Map<number, number>()
    uniqueIds.forEach((id, idx) => idToColorIdx.set(id, idx))

    // ── Build datasets for each cluster ─────────────────────
    const datasets: any[] = uniqueIds.map((clusterId, idx) => {
      const points: { x: number; y: number }[] = []
      for (let i = 0; i < safeData.x.length; i++) {
        if (safeData.labels[i] === clusterId && !safeData.anomalies[i]) {
          points.push({ x: safeData.x[i], y: safeData.y[i] })
        }
      }
      return {
        label: clusterLabel(clusterId),
        data: points,
        backgroundColor: colors[idx],
        pointRadius: 4,
        pointHoverRadius: 7,
        pointBorderWidth: 0,
      }
    })

    // ── Anomaly layer (rendered last → on top) ──────────────
    const anomalyPoints: { x: number; y: number }[] = []
    for (let i = 0; i < safeData.x.length; i++) {
      if (safeData.anomalies[i]) {
        anomalyPoints.push({ x: safeData.x[i], y: safeData.y[i] })
      }
    }
    if (anomalyPoints.length > 0) {
      datasets.push({
        label: ANOMALY_STYLE.label,
        data: anomalyPoints,
        backgroundColor: ANOMALY_STYLE.color,
        pointRadius: ANOMALY_STYLE.pointRadius,
        pointHoverRadius: ANOMALY_STYLE.pointHoverRadius,
        pointStyle: ANOMALY_STYLE.pointStyle,
        pointBorderColor: ANOMALY_STYLE.borderColor,
        pointBorderWidth: 1,
      })
    }

    // ── Highlight Point (The current analysis target) ────────
    if (highlightPoint) {
      datasets.push({
        label: 'Current Target',
        data: [highlightPoint],
        backgroundColor: '#ef4444',
        pointRadius: 10,
        pointHoverRadius: 12,
        pointStyle: 'star',
        borderColor: '#ffffff',
        borderWidth: 2,
        zIndex: 10,
      })
    }

    // ── Render chart ────────────────────────────────────────
    chartRef.current = new Chart(canvasRef.current, {
      type: 'scatter',
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 800, easing: 'easeInOutQuart' },
        plugins: {
          legend: {
            position: 'bottom',
            labels: {
              color: '#94a3b8',
              boxWidth: 8,
              padding: 14,
              font: { size: 11, family: 'Inter' },
              usePointStyle: true,
            },
          },
          tooltip: {
            backgroundColor: 'rgba(255,255,255,0.96)',
            borderColor: 'rgba(37,99,235,0.15)',
            borderWidth: 1,
            titleColor: '#2563eb',
            bodyColor: '#334155',
            padding: 12,
            cornerRadius: 10,
            callbacks: {
              title: (items) => {
                if (!items.length) return ''
                return items[0].dataset.label || ''
              },
              label: (ctx) => {
                const r = ctx.raw as { x: number; y: number }
                return ` PCA: (${r.x.toFixed(2)}, ${r.y.toFixed(2)})`
              },
            },
          },
        },
        scales: {
          x: {
            grid: { color: 'rgba(37,99,235,0.06)', lineWidth: 1 },
            ticks: { color: '#94a3b8', font: { size: 10 } },
            border: { display: false },
          },
          y: {
            grid: { color: 'rgba(37,99,235,0.06)', lineWidth: 1 },
            ticks: { color: '#94a3b8', font: { size: 10 } },
            border: { display: false },
          },
        },
      },
    })

    return () => chartRef.current?.destroy()
  }, [safeData])

  return (
    <div style={{ height: 340, width: '100%', position: 'relative' }}>
      {safeData ? (
        <canvas ref={canvasRef} />
      ) : (
        <div className="shimmer" style={{ width: '100%', height: '100%' }} />
      )}
    </div>
  )
}
