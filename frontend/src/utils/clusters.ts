import { ScatterData } from './api'

export function generateClusterColors(k: number, saturation = 72, lightness = 55, alpha = 0.78): string[] {
  const goldenAngle = 137.508
  return Array.from({ length: k }, (_, index) => {
    const hue = (index * goldenAngle) % 360
    return `hsla(${hue.toFixed(1)}, ${saturation}%, ${lightness}%, ${alpha})`
  })
}

export function generateClusterColorsSolid(k: number, saturation = 72, lightness = 48): string[] {
  const goldenAngle = 137.508
  return Array.from({ length: k }, (_, index) => {
    const hue = (index * goldenAngle) % 360
    return `hsl(${hue.toFixed(1)}, ${saturation}%, ${lightness}%)`
  })
}

export function getUniqueClusters(labels: number[]): number[] {
  const seen = new Set<number>()
  for (const label of labels) {
    if (Number.isFinite(label)) {
      seen.add(label)
    }
  }
  return Array.from(seen).sort((left, right) => left - right)
}

export function getClusterDistribution(labels: number[]): Record<number, number> {
  const distribution: Record<number, number> = {}
  for (const label of labels) {
    if (Number.isFinite(label)) {
      distribution[label] = (distribution[label] || 0) + 1
    }
  }
  return distribution
}

export function validateScatterData(data: ScatterData | null): ScatterData | null {
  if (!data) return null

  const safeLength = Math.min(data.x.length, data.y.length, data.labels.length)
  return {
    ...data,
    x: data.x.slice(0, safeLength),
    y: data.y.slice(0, safeLength),
    labels: data.labels.slice(0, safeLength),
    anomalies:
      data.anomalies.length >= safeLength
        ? data.anomalies.slice(0, safeLength)
        : [...data.anomalies.slice(0, safeLength), ...Array(safeLength - data.anomalies.length).fill(false)],
    anomaly_scores:
      data.anomaly_scores.length >= safeLength
        ? data.anomaly_scores.slice(0, safeLength)
        : [...data.anomaly_scores.slice(0, safeLength), ...Array(safeLength - data.anomaly_scores.length).fill(0)],
  }
}

export const ANOMALY_STYLE = {
  color: 'rgba(220, 38, 38, 0.88)',
  borderColor: '#dc2626',
  label: 'Anomaly',
  pointRadius: 7,
  pointHoverRadius: 9,
  pointStyle: 'triangle' as const,
}

export function clusterLabel(id: number): string {
  return `Cluster ${id}`
}
