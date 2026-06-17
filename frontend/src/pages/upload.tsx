import Link from 'next/link'
import { useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import Head from 'next/head'
import { AlertCircle, AlertTriangle, CheckCircle, CloudUpload, FileText, Upload, X } from 'lucide-react'
import { useRouter } from 'next/router'

import DashboardLayout from '../components/DashboardLayout'
import { useHealth } from '../context/HealthContext'
import { UploadResponse, uploadData } from '../utils/api'

interface UploadSession {
  dataset_id: string
  dataset_version: number
  upload_id: string
  upload_timestamp: string
  rows_processed: number
  unique_users: number
  columns: string[]
  preview: Record<string, unknown>[]
  quality_score: number
  capabilities: Record<string, boolean>
  missing_features: string[]
  warnings: UploadResponse['warnings']
  job_id?: string
  session_id?: string
}

export default function UploadPage() {
  const inputRef = useRef<HTMLInputElement>(null)
  const router = useRouter()
  const { isOffline, checkHealth } = useHealth()

  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<UploadResponse | null>(null)
  const [showOfflineOverlay, setShowOfflineOverlay] = useState(false)

  const persistUploadSession = (upload: UploadResponse) => {
    const session: UploadSession = {
      dataset_id: upload.dataset_id,
      dataset_version: upload.dataset_version,
      upload_id: upload.upload_id,
      upload_timestamp: upload.upload_timestamp,
      rows_processed: upload.rows_processed,
      unique_users: upload.unique_users,
      columns: upload.columns,
      preview: upload.preview,
      quality_score: upload.data_quality_score,
      capabilities: upload.capabilities,
      missing_features: upload.missing_features,
      warnings: upload.warnings,
      job_id: upload.job_id,
      session_id: upload.session_id,
    }
    window.localStorage.setItem('lastUploadSession', JSON.stringify(session))
  }

  const handleFile = async (file: File) => {
    const healthy = await checkHealth({ interactive: true })
    if (!healthy) {
      setShowOfflineOverlay(true)
      return
    }

    if (!file.name.toLowerCase().endsWith('.csv')) {
      setError('Only CSV files are supported.')
      return
    }

    setBusy(true)
    setProgress(0)
    setError(null)
    setResult(null)

    try {
      const upload = await uploadData(file, (event: { loaded?: number; total?: number }) => {
        if (event.total) {
          setProgress(Math.min(100, Math.round((event.loaded ?? 0) / event.total * 100)))
        }
      })

      setProgress(100)
      setResult(upload)
      if (typeof window !== 'undefined') {
        persistUploadSession(upload)
      }
    } catch (err: any) {
      const detail = err?.response?.data?.detail
      if (typeof detail === 'string') {
        setError(detail)
      } else if (detail?.errors?.length) {
        setError(detail.errors.join(' '))
      } else {
        setError(err?.message || 'Upload failed')
      }
      setProgress(0)
    } finally {
      setBusy(false)
    }
  }

  const openAnalyzeWorkspace = () => {
    if (!result) return
    const query = result.job_id
      ? `?datasetId=${encodeURIComponent(result.dataset_id)}&jobId=${encodeURIComponent(result.job_id)}`
      : `?datasetId=${encodeURIComponent(result.dataset_id)}`
    router.push(`/analyze${query}`)
  }

  return (
    <>
      <Head>
        <title>HealthTraj AI | Upload</title>
      </Head>

      <div className="bg-gradient-animated" />
      <div className="dot-grid" />
      <div className="blob blob-1" />
      <div className="blob blob-2" />

      <DashboardLayout>
        <div style={{ padding: '32px 32px 48px' }}>
          <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} style={{ marginBottom: 26 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <Upload size={13} color="#2563eb" />
              <p className="label-text">Data Ingestion</p>
            </div>
            <h1 className="page-title grad-underline">
              <span className="grad-text">Upload Wearable Data</span>
            </h1>
            <p style={{ fontSize: 13, color: '#64748b', marginTop: 6 }}>
              Upload a CSV, review the data-quality signals, and continue into trajectory analysis.
            </p>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            style={{ padding: '56px 24px', display: 'flex', flexDirection: 'column', alignItems: 'center', marginBottom: 18 }}
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault()
              setDragging(false)
              const file = event.dataTransfer.files?.[0]
              if (file) handleFile(file)
            }}
            onClick={() => !busy && inputRef.current?.click()}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".csv"
              style={{ display: 'none' }}
              onChange={(event) => {
                const file = event.target.files?.[0]
                if (file) handleFile(file)
              }}
            />

            <div
              style={{
                width: 64,
                height: 64,
                borderRadius: 18,
                background: 'linear-gradient(135deg,rgba(37,99,235,0.1),rgba(79,70,229,0.08))',
                border: '1px solid rgba(37,99,235,0.2)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                marginBottom: 16,
                boxShadow: '0 4px 16px rgba(37,99,235,0.12)',
              }}
            >
              <CloudUpload size={28} color={dragging ? '#2563eb' : '#94a3b8'} />
            </div>

            {busy ? (
              <div style={{ width: '100%', maxWidth: 320 }}>
                <p style={{ fontSize: 13, fontWeight: 600, textAlign: 'center', color: '#334155', marginBottom: 12 }}>
                  Uploading and validating dataset...
                </p>
                <div className="prog-track">
                  <motion.div className="prog-fill" animate={{ width: `${progress}%` }} transition={{ duration: 0.25 }} />
                </div>
              </div>
            ) : (
              <>
                <p style={{ fontSize: 15, fontWeight: 600, color: dragging ? '#2563eb' : '#334155' }}>
                  {dragging ? 'Drop your CSV to upload' : 'Drop your CSV here or click to browse'}
                </p>
                <p style={{ fontSize: 12, color: '#94a3b8', marginTop: 6 }}>
                  Fitbit-style exports and compatible wearable daily summaries are supported.
                </p>
              </>
            )}
          </motion.div>

          <motion.div className="glass" style={{ padding: 22, marginBottom: 16 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
              <FileText size={17} color="#2563eb" />
              <h3 className="section-title">Recommended Columns</h3>
            </div>
            <div style={{ overflowX: 'auto' }}>
              <table className="data-table" style={{ fontSize: 12 }}>
                <thead>
                  <tr>
                    {['user_id', 'date', 'TotalSteps', 'Calories', 'TotalMinutesAsleep', 'hr_mean'].map((header) => (
                      <th key={header} style={{ fontFamily: 'monospace', color: '#2563eb' }}>
                        {header}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    {['u_001', '2024-03-15', '10234', '2140', '418', '71.2'].map((value) => (
                      <td key={value} style={{ fontFamily: 'monospace' }}>
                        {value}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </motion.div>

          {error && (
            <div
              className="alert-box"
              style={{
                background: 'rgba(220,38,38,0.06)',
                border: '1px solid rgba(220,38,38,0.2)',
                color: '#dc2626',
                marginBottom: 14,
                borderRadius: 14,
              }}
            >
              <AlertCircle size={15} style={{ flexShrink: 0 }} />
              <p style={{ fontSize: 13 }}>{error}</p>
            </div>
          )}

          {result && (
            <motion.div className="glass" style={{ padding: 22 }} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14, flexWrap: 'wrap' }}>
                <CheckCircle size={17} color="#059669" />
                <div>
                  <h3 className="section-title">{result.filename}</h3>
                  <p style={{ fontSize: 12, color: '#64748b', marginTop: 4 }}>{result.message}</p>
                  <p style={{ fontSize: 11, color: '#94a3b8', marginTop: 6 }}>
                    Dataset {result.dataset_id} | v{result.dataset_version} | {result.rows_processed.toLocaleString()} rows
                  </p>
                </div>
                <span className="badge badge-low" style={{ marginLeft: 'auto' }}>
                  {result.status}
                </span>
              </div>

              <div className="glass glass-sm" style={{ padding: 14, marginBottom: 16 }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                  <div>
                    <p className="label-text" style={{ marginBottom: 6 }}>Data Quality Score</p>
                    <p className="value-num" style={{ margin: 0 }}>{(result.data_quality_score * 100).toFixed(1)}%</p>
                  </div>
                  <div style={{ flex: 1, minWidth: 240, background: '#e2e8f0', borderRadius: 999, height: 12, overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${Math.round(result.data_quality_score * 100)}%`,
                        height: '100%',
                        borderRadius: 999,
                        background: result.data_quality_score >= 0.7 ? '#22c55e' : '#f59e0b',
                      }}
                    />
                  </div>
                </div>
                {result.quality_metrics && (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 10, marginTop: 12, fontSize: 12, color: '#475569' }}>
                    <div>Missing: {(result.quality_metrics.missing_pct * 100).toFixed(1)}%</div>
                    <div>Imputed: {(result.quality_metrics.imputed_pct * 100).toFixed(1)}%</div>
                    <div>Invalid: {(result.quality_metrics.invalid_pct * 100).toFixed(1)}%</div>
                  </div>
                )}
              </div>

              {result.warnings && result.warnings.length > 0 && (
                <div className="glass glass-sm" style={{ padding: 14, marginBottom: 16, borderColor: 'rgba(245,158,11,0.2)' }}>
                  <p className="label-text" style={{ marginBottom: 8 }}>Warnings</p>
                  <div style={{ display: 'grid', gap: 10 }}>
                    {result.warnings.map((warning, index) => (
                      <div key={`${warning.type}-${index}`} style={{ display: 'flex', gap: 10, alignItems: 'flex-start', fontSize: 12, color: '#334155' }}>
                        <span
                          style={{
                            minWidth: 72,
                            padding: '2px 8px',
                            borderRadius: 999,
                            background: warning.severity === 'ERROR' ? 'rgba(239,68,68,0.12)' : 'rgba(245,158,11,0.12)',
                            color: warning.severity === 'ERROR' ? '#b91c1c' : '#854d0e',
                            fontWeight: 600,
                            fontSize: 11,
                            textAlign: 'center',
                          }}
                        >
                          {warning.severity}
                        </span>
                        <div>
                          <p style={{ margin: 0, fontWeight: 600 }}>
                            {warning.type}
                            {warning.field ? ` | ${warning.field}` : ''}
                          </p>
                          <p style={{ margin: '4px 0 0', color: '#475569' }}>{warning.message}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 12, marginBottom: 16 }}>
                <div className="glass glass-sm">
                  <p className="label-text">Users</p>
                  <p className="value-num">{result.unique_users}</p>
                </div>
                <div className="glass glass-sm">
                  <p className="label-text">Columns</p>
                  <p className="value-num">{result.columns.length}</p>
                </div>
                <div className="glass glass-sm">
                  <p className="label-text">Preview Rows</p>
                  <p className="value-num">{result.preview.length}</p>
                </div>
              </div>

              <div className="glass glass-sm" style={{ padding: 16, marginBottom: 20, background: 'rgba(255,255,255,0.4)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, gap: 12, flexWrap: 'wrap' }}>
                  <p className="label-text" style={{ margin: 0 }}>System Capabilities</p>
                  {result.missing_features.length > 0 && (
                    <span style={{ fontSize: 11, color: '#dc2626', fontWeight: 600 }}>
                      Missing features: {result.missing_features.join(', ')}
                    </span>
                  )}
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 10 }}>
                  {Object.entries(result.capabilities).map(([key, enabled]) => (
                    <div
                      key={key}
                      style={{
                        padding: '8px 12px',
                        borderRadius: 8,
                        fontSize: 12,
                        fontWeight: 600,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                        background: enabled ? 'rgba(16,185,129,0.08)' : 'rgba(220,38,38,0.05)',
                        color: enabled ? '#059669' : '#94a3b8',
                        border: `1px solid ${enabled ? 'rgba(16,185,129,0.2)' : 'rgba(220,38,38,0.1)'}`,
                      }}
                    >
                      {enabled ? <CheckCircle size={14} /> : <AlertTriangle size={14} color="#dc2626" />}
                      {key.split('_').map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join(' ')}
                    </div>
                  ))}
                </div>
              </div>

              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 20 }}>
                <button onClick={openAnalyzeWorkspace} className="btn-primary" style={{ minWidth: 180 }}>
                  Open Analysis Workspace
                </button>
                <Link href="/" className="btn-ghost" style={{ minWidth: 160, justifyContent: 'center' }}>
                  Back to Dashboard
                </Link>
              </div>

              <div style={{ overflowX: 'auto' }}>
                <table className="data-table" style={{ fontSize: 12 }}>
                  <thead>
                    <tr>
                      {result.columns.slice(0, 8).map((column) => (
                        <th key={column} style={{ fontFamily: 'monospace', color: '#2563eb' }}>
                          {column}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {result.preview.map((row, index) => (
                      <tr key={index}>
                        {result.columns.slice(0, 8).map((column) => (
                          <td key={column} style={{ fontFamily: 'monospace' }}>
                            {row[column] == null || row[column] === '' ? '—' : String(row[column]).slice(0, 18)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </motion.div>
          )}

          <AnimatePresence>
            {showOfflineOverlay && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                style={{
                  position: 'fixed',
                  inset: 0,
                  background: 'rgba(15,23,42,0.8)',
                  backdropFilter: 'blur(8px)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  zIndex: 10000,
                }}
              >
                <motion.div
                  initial={{ scale: 0.95, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  className="glass"
                  style={{ padding: 32, maxWidth: 420, textAlign: 'center', position: 'relative' }}
                >
                  <button
                    onClick={() => setShowOfflineOverlay(false)}
                    style={{ position: 'absolute', top: 16, right: 16, background: 'none', border: 'none', cursor: 'pointer' }}
                  >
                    <X size={20} color="#94a3b8" />
                  </button>
                  <div
                    style={{
                      width: 64,
                      height: 64,
                      background: 'rgba(239,68,68,0.1)',
                      borderRadius: '50%',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      margin: '0 auto 20px',
                    }}
                  >
                    <AlertTriangle size={32} color="#ef4444" />
                  </div>
                  <h2 style={{ fontSize: 20, fontWeight: 800, color: '#1e293b', marginBottom: 12 }}>Server Unreachable</h2>
                  <p style={{ fontSize: 14, color: '#475569', lineHeight: 1.6, marginBottom: 24 }}>
                    The backend is offline, so uploads cannot be validated right now.
                  </p>
                  <div style={{ display: 'flex', gap: 10 }}>
                    <button
                      onClick={async () => {
                        const healthy = await checkHealth({ interactive: true })
                        if (healthy) setShowOfflineOverlay(false)
                      }}
                      className="btn-primary"
                      style={{ flex: 1 }}
                    >
                      Retry
                    </button>
                    <button onClick={() => setShowOfflineOverlay(false)} className="btn-ghost" style={{ flex: 1 }}>
                      Cancel
                    </button>
                  </div>
                </motion.div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </DashboardLayout>
    </>
  )
}
