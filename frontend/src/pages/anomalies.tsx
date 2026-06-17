import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import Head from 'next/head'
import { AlertTriangle, CheckCircle, Shield } from 'lucide-react'

import DashboardLayout from '../components/DashboardLayout'
import { ScatterData, getScatter } from '../utils/api'

interface AnomalyRow {
  idx: number
  x: number
  y: number
  label: number
  score: number
}

export default function AnomaliesPage() {
  const [data, setData] = useState<ScatterData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let datasetId: string | undefined
    if (typeof window !== 'undefined') {
      const raw = window.localStorage.getItem('lastUploadSession')
      if (raw) {
        try {
          datasetId = JSON.parse(raw).dataset_id
        } catch {}
      }
    }
    getScatter('pca', { datasetId })
      .then(setData)
      .catch((err: any) => setError(err?.message || 'Unable to load anomaly view.'))
      .finally(() => setLoading(false))
  }, [])

  const anomalyRows = useMemo<AnomalyRow[]>(() => {
    if (!data) return []
    return data.anomalies
      .map((isAnomaly, index) => ({
        idx: index,
        x: data.x[index],
        y: data.y[index],
        label: data.labels[index],
        score: data.anomaly_scores[index] ?? 0,
        isAnomaly,
      }))
      .filter((row) => row.isAnomaly)
      .sort((a, b) => b.score - a.score)
      .slice(0, 50)
      .map(({ isAnomaly, ...row }) => row)
  }, [data])

  const flaggedCount = data ? data.anomalies.filter(Boolean).length : 0
  const totalWindows = data ? data.anomalies.length : 0
  const anomalyRate = totalWindows > 0 ? ((flaggedCount / totalWindows) * 100).toFixed(1) : '—'

  const riskLevel = (score: number) => {
    if (score >= 0.85) return 'HIGH'
    if (score >= 0.65) return 'MEDIUM'
    return 'LOW'
  }

  return (
    <>
      <Head>
        <title>HealthTraj AI | Anomalies</title>
      </Head>

      <div className="bg-gradient-animated" />
      <div className="dot-grid" />
      <div className="blob blob-1" />
      <div className="blob blob-2" />

      <DashboardLayout>
        <div style={{ padding: '32px 32px 48px' }}>
          <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} style={{ marginBottom: 26 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <AlertTriangle size={13} color="#dc2626" />
              <p className="label-text">Reference Anomaly View</p>
            </div>
            <h1 className="page-title grad-underline">
              <span className="grad-text">Anomaly Detection</span>
            </h1>
            <p style={{ fontSize: 13, color: '#64748b', marginTop: 6 }}>
              Backend-backed anomaly flags and scores from rolling windows in the latest processed upload.
            </p>
          </motion.div>

          {error && (
            <div className="alert-box" style={{ background: 'rgba(220,38,38,0.05)', border: '1px solid rgba(220,38,38,0.2)', color: '#dc2626', marginBottom: 18, borderRadius: 14 }}>
              <p style={{ fontSize: 13 }}>{error}</p>
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 14, marginBottom: 20 }}>
            {[
              { label: 'Total Windows', value: loading ? '—' : totalWindows.toLocaleString(), color: '#2563eb', Icon: Shield },
              { label: 'Flagged Windows', value: loading ? '—' : flaggedCount.toLocaleString(), color: '#dc2626', Icon: AlertTriangle },
              { label: 'Anomaly Rate', value: loading ? '—' : `${anomalyRate}%`, color: '#d97706', Icon: AlertTriangle },
            ].map(({ label, value, color, Icon }, index) => (
              <motion.div key={label} className="glass glass-lift" style={{ padding: '20px', textAlign: 'center' }} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * 0.08 }}>
                <Icon size={20} color={color} style={{ margin: '0 auto 8px', opacity: 0.8 }} />
                <p className="label-text" style={{ marginBottom: 6 }}>{label}</p>
                <p className="value-num" style={{ color }}>{value}</p>
              </motion.div>
            ))}
          </div>

          <motion.div className="glass" style={{ padding: 24 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
              <div className="accent-stripe" style={{ background: 'linear-gradient(180deg,#dc2626,#f59e0b)' }} />
              <h3 className="section-title">Top Anomalous Windows</h3>
            </div>

            {loading ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {Array.from({ length: 5 }).map((_, index) => (
                  <div key={index} className="shimmer" style={{ height: 46 }} />
                ))}
              </div>
            ) : anomalyRows.length === 0 ? (
              <div style={{ textAlign: 'center', padding: '56px 0' }}>
                <CheckCircle size={42} color="#059669" style={{ margin: '0 auto 10px', opacity: 0.35 }} />
                <p style={{ fontSize: 14, color: '#94a3b8' }}>No anomalies are currently flagged in the reference set.</p>
              </div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      {['Window #', 'Cluster', 'PCA X', 'PCA Y', 'Score', 'Risk'].map((header) => (
                        <th key={header}>{header}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {anomalyRows.map((row, index) => {
                      const risk = riskLevel(row.score)
                      return (
                        <motion.tr key={row.idx} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: index * 0.03 }}>
                          <td style={{ fontWeight: 700, color: '#0f172a' }}>{row.idx}</td>
                          <td>
                            <span
                              style={{
                                background: 'rgba(37,99,235,0.08)',
                                color: '#2563eb',
                                border: '1px solid rgba(37,99,235,0.18)',
                                borderRadius: 7,
                                padding: '3px 9px',
                                fontSize: 11,
                                fontWeight: 700,
                              }}
                            >
                              #{row.label}
                            </span>
                          </td>
                          <td style={{ fontFamily: 'monospace', fontSize: 12 }}>{row.x.toFixed(3)}</td>
                          <td style={{ fontFamily: 'monospace', fontSize: 12 }}>{row.y.toFixed(3)}</td>
                          <td style={{ fontWeight: 700 }}>{(row.score * 100).toFixed(1)}%</td>
                          <td>
                            <span className={`badge badge-${risk === 'LOW' ? 'low' : risk === 'MEDIUM' ? 'med' : 'high'}`}>{risk}</span>
                          </td>
                        </motion.tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </motion.div>
        </div>
      </DashboardLayout>
    </>
  )
}
