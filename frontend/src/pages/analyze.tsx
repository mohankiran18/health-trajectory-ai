import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import Head from 'next/head'
import { Activity, AlertCircle, AlertTriangle, Download, FileText, Loader2, RotateCcw, TrendingUp, X, Zap, CheckCircle } from 'lucide-react'

import AnomalyAlert from '../components/AnomalyAlert'
import DashboardLayout from '../components/DashboardLayout'
import SensorTrendChart from '../components/SensorTrendChart'
import { useHealth } from '../context/HealthContext'
import {
  AnomalyResult,
  DailySample,
  ReportRequestPayload,
  ScatterData,
  UploadStatusResponse,
  UploadedDatasetResponse,
  analyzeTrajectory,
  generateReport,
  getUploadStatus,
  getUploadedDataset,
  explainCluster,
  explainAnomaly,
} from '../utils/api'
import { getDayLabel, getDayLabels } from '../utils/dateLabels'
import ClusterScatter from '../components/ClusterScatter'

type EditableSample = {
  user_id: string
  date: string
  TotalSteps: number | null
  Calories: number | null
  VeryActiveMinutes: number | null
  SedentaryMinutes: number | null
  TotalMinutesAsleep: number | null
  hr_mean: number | null
  hr_std: number | null
}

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
  warnings?: Array<{ type: string; message: string; field?: string; severity: string }>
  job_id?: string
}

const FIELDS: Array<[keyof EditableSample, string, string]> = [
  ['TotalSteps', 'Steps', 'count'],
  ['Calories', 'Calories', 'kcal'],
  ['VeryActiveMinutes', 'Active', 'min'],
  ['SedentaryMinutes', 'Sedentary', 'min'],
  ['TotalMinutesAsleep', 'Sleep', 'min'],
  ['hr_mean', 'HR', 'bpm'],
  ['hr_std', 'HR Std', 'bpm'],
]

const LOADING_STEPS = [
  'Preparing uploaded dataset...',
  'Validating feature coverage...',
  'Scaling and projecting features...',
  'Running clustering and anomaly models...',
  'Generating trajectory explanation...',
]

function createDemoWindow(): EditableSample[] {
  const base = new Date('2024-03-01')
  return Array.from({ length: 7 }, (_, index) => {
    const date = new Date(base)
    date.setDate(base.getDate() + index)
    return {
      user_id: 'demo_user',
      date: date.toISOString().slice(0, 10),
      TotalSteps: 7000 + index * 450,
      Calories: 1950 + index * 35,
      VeryActiveMinutes: 20 + index,
      SedentaryMinutes: 720 - index * 12,
      TotalMinutesAsleep: 410 + index * 4,
      hr_mean: 72 - index * 0.4,
      hr_std: 5 + index * 0.1,
    }
  })
}

function sanitizeSamples(samples: Record<string, unknown>[]): EditableSample[] {
  return samples.slice(0, 7).map((sample, index) => ({
    user_id: String(sample.user_id ?? `user_${index + 1}`),
    date: String(sample.date ?? `2024-03-${String(index + 1).padStart(2, '0')}`),
    TotalSteps: toNullableNumber(sample.TotalSteps),
    Calories: toNullableNumber(sample.Calories),
    VeryActiveMinutes: toNullableNumber(sample.VeryActiveMinutes),
    SedentaryMinutes: toNullableNumber(sample.SedentaryMinutes),
    TotalMinutesAsleep: toNullableNumber(sample.TotalMinutesAsleep),
    hr_mean: toNullableNumber(sample.hr_mean),
    hr_std: toNullableNumber(sample.hr_std),
  }))
}

function toNullableNumber(value: unknown): number | null {
  if (value == null || value === '') return null
  const num = Number(value)
  return Number.isFinite(num) ? num : null
}

function isReadyForAnalysis(window: EditableSample[]) {
  return window.every((sample) =>
    FIELDS.every(([field]) => typeof sample[field] === 'number' && Number.isFinite(sample[field] as number)),
  )
}

function toAnalysisWindow(window: EditableSample[]): DailySample[] {
  return window.map((sample) => ({
    user_id: sample.user_id,
    date: sample.date,
    TotalSteps: sample.TotalSteps ?? 0,
    Calories: sample.Calories ?? 0,
    VeryActiveMinutes: sample.VeryActiveMinutes ?? 0,
    SedentaryMinutes: sample.SedentaryMinutes ?? 0,
    TotalMinutesAsleep: sample.TotalMinutesAsleep ?? 0,
    hr_mean: sample.hr_mean ?? 0,
    hr_std: sample.hr_std ?? 0,
  }))
}

function toClusterScatterData(analysis: AnomalyResult | null): ScatterData | null {
  const labels = analysis?.clusters?.labels
  if (!labels?.length) return null

  const uniqueLabels = Array.from(new Set(labels)).sort((left, right) => left - right)
  const clusterOffsets = new Map(uniqueLabels.map((label, index) => [label, index]))
  const x: number[] = []
  const y: number[] = []

  labels.forEach((label, index) => {
    const clusterIndex = clusterOffsets.get(label) ?? 0
    const angle = index * 2.399963
    const radius = 0.45 + (index % 11) * 0.045
    x.push(clusterIndex * 1.85 + Math.cos(angle) * radius)
    y.push(Math.sin(angle) * radius + ((index % 5) - 2) * 0.08)
  })

  const distribution =
    analysis?.clusters?.distribution ??
    labels.reduce<Record<string, number>>((acc, label) => {
      acc[String(label)] = (acc[String(label)] ?? 0) + 1
      return acc
    }, {})

  return {
    method: 'analysis-clusters',
    x,
    y,
    labels,
    anomalies: labels.map(() => false),
    anomaly_scores: labels.map(() => 0),
    distribution,
    k: uniqueLabels.length,
    cluster_summary: analysis?.clusters?.cluster_summary,
  }
}

export default function AnalyzePage() {
  const { isOffline, checkHealth } = useHealth()

  const [windowData, setWindowData] = useState<EditableSample[]>(createDemoWindow())
  const [analysis, setAnalysis] = useState<AnomalyResult | null>(null)
  const [uploadSession, setUploadSession] = useState<UploadSession | null>(null)
  const [jobStatus, setJobStatus] = useState<UploadStatusResponse | null>(null)
  const [datasetState, setDatasetState] = useState<'idle' | 'waiting' | 'ready' | 'failed'>('idle')
  const [stage, setStage] = useState<'preview' | 'loading' | 'results'>('preview')
  const [loadingStep, setLoadingStep] = useState(0)
  const [loadingDataset, setLoadingDataset] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showOfflineOverlay, setShowOfflineOverlay] = useState(false)
  const [clusterExplanation, setClusterExplanation] = useState<{label: string, summary: string} | null>(null)
  const [anomalyExplanation, setAnomalyExplanation] = useState<{summary: string, recommendation: string} | null>(null)
  const [isExplaining, setIsExplaining] = useState(false)
  const [isGeneratingPdf, setIsGeneratingPdf] = useState(false)
  const [pdfToast, setPdfToast] = useState<{ type: 'success' | 'error'; message: string } | null>(null)

  useEffect(() => {
    if (typeof window === 'undefined') return

    const params = new URLSearchParams(window.location.search)
    const datasetId = params.get('datasetId')
    const jobId = params.get('jobId')

    const savedSessionRaw = window.localStorage.getItem('lastUploadSession')
    const savedAnalysisRaw = window.localStorage.getItem('lastAnalysisResult')

    if (savedAnalysisRaw) {
      try {
        setAnalysis(JSON.parse(savedAnalysisRaw))
      } catch {
        window.localStorage.removeItem('lastAnalysisResult')
      }
    }

    if (savedSessionRaw) {
      try {
        const savedSession = JSON.parse(savedSessionRaw) as UploadSession
        if (!datasetId || savedSession.dataset_id === datasetId) {
          setUploadSession({
            ...savedSession,
            job_id: savedSession.job_id || jobId || undefined,
          })
        }
      } catch {
        window.localStorage.removeItem('lastUploadSession')
      }
    }
  }, [])

  useEffect(() => {
    if (!uploadSession?.dataset_id) return

    let active = true
    let intervalHandle: ReturnType<typeof setInterval> | null = null
    let isPolling = false

    const loadDataset = async () => {
      if (isPolling) return
      isPolling = true

      try {
        if (uploadSession.job_id) {
          const status = await getUploadStatus(uploadSession.job_id)
          if (!active) return
          setJobStatus(status)

          if (status.status === 'completed' || status.status === 'failed') {
            if (intervalHandle) {
              clearInterval(intervalHandle)
              intervalHandle = null
            }
          }

          if (status.status === 'failed') {
            setDatasetState('failed')
            setError(status.error_message || 'Upload processing failed.')
            setLoadingDataset(false)
            return
          }

          if (status.status !== 'completed') {
            setDatasetState('waiting')
            setLoadingDataset(true)
            return
          }
        }

        const dataset = await getUploadedDataset(uploadSession.dataset_id, 7)
        if (!active) return

        const samples = sanitizeSamples(dataset.samples || [])
        if (samples.length > 0) {
          while (samples.length < 7) {
            const last = samples[samples.length - 1]
            const nextDate = new Date(last.date)
            nextDate.setDate(nextDate.getDate() + 1)
            samples.push({
              ...last,
              date: nextDate.toISOString().slice(0, 10),
            })
          }
          setWindowData(samples)
          setDatasetState('ready')
          setStage('preview')
        } else {
          setDatasetState('failed')
          setError('No usable rows were found in the processed dataset.')
        }

        if (intervalHandle) {
          clearInterval(intervalHandle)
          intervalHandle = null
        }
        setLoadingDataset(false)
      } catch (err: any) {
        if (!active) return
        const detail = err?.response?.data?.detail
        if (err?.response?.status === 202 || detail?.status === 'queued' || detail?.status === 'processing') {
          setDatasetState('waiting')
          setLoadingDataset(true)
          return
        }

        if (intervalHandle) {
          clearInterval(intervalHandle)
          intervalHandle = null
        }
        setDatasetState('failed')
        setError(typeof detail === 'string' ? detail : err?.message || 'Failed to load processed dataset.')
        setLoadingDataset(false)
      } finally {
        isPolling = false
      }
    }

    setLoadingDataset(true)
    setError(null)
    loadDataset()

    if (uploadSession.job_id) {
      intervalHandle = setInterval(loadDataset, 3000)
    }

    return () => {
      active = false
      if (intervalHandle) clearInterval(intervalHandle)
    }
  }, [uploadSession?.dataset_id, uploadSession?.job_id])

  useEffect(() => {
    if (stage !== 'loading') return
    const handle = setInterval(() => {
      setLoadingStep((current) => (current < LOADING_STEPS.length - 1 ? current + 1 : current))
    }, 800)
    return () => clearInterval(handle)
  }, [stage])

  const chartLabels = useMemo(() => getDayLabels(windowData.length), [windowData.length])
  const chartDatasets = useMemo(
    () => [
      {
        label: 'Steps',
        data: windowData.map((sample) => sample.TotalSteps ?? 0),
        color: 'rgb(37,99,235)',
      },
      {
        label: 'Sleep',
        data: windowData.map((sample) => sample.TotalMinutesAsleep ?? 0),
        color: 'rgb(124,58,237)',
      },
      {
        label: 'Heart Rate',
        data: windowData.map((sample) => sample.hr_mean ?? 0),
        color: 'rgb(220,38,38)',
      },
    ],
    [windowData],
  )
  const clusterScatterData = useMemo(() => toClusterScatterData(analysis), [analysis])

  const missingFieldCount = useMemo(
    () =>
      windowData.reduce(
        (count, sample) => count + FIELDS.filter(([field]) => sample[field] == null).length,
        0,
      ),
    [windowData],
  )

  const updateValue = (dayIndex: number, field: keyof EditableSample, rawValue: string) => {
    setWindowData((current) => {
      const next = [...current]
      next[dayIndex] = {
        ...next[dayIndex],
        [field]: rawValue.trim() === '' ? null : Number(rawValue),
      }
      return next
    })
  }

  const resetWindow = () => {
    setAnalysis(null)
    setError(null)
    setStage('preview')
    setLoadingStep(0)
    setWindowData(createDemoWindow())
    setClusterExplanation(null)
    setAnomalyExplanation(null)
    setPdfToast(null)
  }

  const downloadPdfReport = async () => {
    if (!analysis) return
    setIsGeneratingPdf(true)
    setPdfToast(null)
    try {
      const payload: ReportRequestPayload = {
        is_anomaly: analysis.is_anomaly,
        anomaly_score: analysis.anomaly_score,
        risk_level: analysis.risk_level,
        pattern: analysis.pattern,
        cluster_id: analysis.cluster_id,
        pca_x: analysis.pca_x,
        pca_y: analysis.pca_y,
        anomaly_scores: {
          if_score: analysis.if_score ?? null,
          dense_score: analysis.dense_score ?? null,
          lstm_score: analysis.lstm_score ?? null,
          ensemble_score: analysis.ensemble_score ?? null,
          method_agreement: analysis.method_agreement ?? null,
          temporal_confirmed: analysis.temporal_confirmed ?? null,
        },
        trajectory_details: analysis.trajectory_details ?? null,
        cluster_summary: analysis.clusters?.cluster_summary ?? [],
        silhouette: analysis.silhouette ?? null,
        model: analysis.model ?? null,
        k: analysis.k ?? null,
        pca_components: analysis.pca_components ?? null,
        features_used: analysis.features_used ?? [],
        window_data: toAnalysisWindow(windowData),
        dataset_id: uploadSession?.dataset_id ?? null,
        source_type: analysis.source_type ?? null,
        cluster_explanation: clusterExplanation,
        anomaly_explanation: anomalyExplanation,
      }
      await generateReport(payload)
      setPdfToast({ type: 'success', message: 'PDF report downloaded successfully!' })
    } catch (err: any) {
      const detail = err?.response?.data?.detail
      setPdfToast({ type: 'error', message: typeof detail === 'string' ? detail : 'Failed to generate PDF report.' })
    } finally {
      setIsGeneratingPdf(false)
      setTimeout(() => setPdfToast(null), 5000)
    }
  }

  const runAnalysis = async () => {
    const healthy = await checkHealth({ interactive: true })
    if (!healthy) {
      setShowOfflineOverlay(true)
      return
    }
    if (!isReadyForAnalysis(windowData)) {
      setError('Complete all numeric fields before running analysis. Missing values are shown as —.')
      return
    }

    setError(null)
    setStage('loading')
    setLoadingStep(0)

    try {
      const result = await analyzeTrajectory(toAnalysisWindow(windowData))
      setAnalysis(result)
      setStage('results')
      if (typeof window !== 'undefined') {
        window.localStorage.setItem('lastAnalysisResult', JSON.stringify(result))
      }
      
      // Async fetch explanations using Gemini
      setIsExplaining(true)
      const currentWindow = toAnalysisWindow(windowData)
      const avgFeatures = currentWindow.reduce((acc, curr) => {
         acc.Steps = (acc.Steps || 0) + curr.TotalSteps / 7
         acc.Sleep = (acc.Sleep || 0) + curr.TotalMinutesAsleep / 7
         return acc
      }, {} as any)
      
      const explainPromises = []
      if (result.cluster_id != null && result.clusters?.cluster_summary) {
        const stats = result.clusters.cluster_summary.find(c => c.cluster === result.cluster_id)
        if (stats) {
          explainPromises.push(explainCluster(result.cluster_id, stats).then(res => setClusterExplanation(res.explanation)).catch(console.error))
        }
      }
      if (result.anomaly_score != null) {
        explainPromises.push(explainAnomaly(result.anomaly_score, avgFeatures, result.risk_level).then(res => setAnomalyExplanation(res.explanation)).catch(console.error))
      }
      await Promise.all(explainPromises)
      setIsExplaining(false)

    } catch (err: any) {
      const detail = err?.response?.data?.detail
      setError(typeof detail === 'string' ? detail : err?.message || 'Analysis failed.')
      setStage('preview')
    }
  }

  return (
    <>
      <Head>
        <title>HealthTraj AI | Analyze</title>
      </Head>

      <DashboardLayout>
        <div style={{ padding: '32px 32px 48px', maxWidth: 1280, margin: '0 auto' }}>
          <div style={{ marginBottom: 26 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <Activity size={13} color="#2563eb" />
              <p className="label-text">Trajectory Analysis</p>
            </div>
            <h1 className="page-title grad-underline">
              <span className="grad-text">Preview, Analyze, Interpret</span>
            </h1>
            <p style={{ fontSize: 13, color: '#64748b', marginTop: 6 }}>
              Review the 7-day window, run the ML pipeline, and inspect the resulting cluster and anomaly signals.
            </p>
          </div>

          {uploadSession && (
            <div className="glass" style={{ padding: 18, marginBottom: 18 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
                <div>
                  <p className="label-text">Uploaded Dataset</p>
                  <p style={{ fontSize: 14, fontWeight: 700, color: '#0f172a', marginTop: 6 }}>
                    {uploadSession.dataset_id} | v{uploadSession.dataset_version}
                  </p>
                  <p style={{ fontSize: 12, color: '#64748b', marginTop: 4 }}>
                    {datasetState === 'waiting'
                      ? 'Backend is still processing this upload.'
                      : datasetState === 'ready'
                        ? 'Processed dataset loaded into the analysis workspace.'
                        : 'Using the stored upload context for analysis.'}
                  </p>
                </div>
                <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                  <span className={`badge badge-${datasetState === 'failed' ? 'high' : datasetState === 'waiting' ? 'med' : 'low'}`}>
                    {datasetState === 'idle' ? 'saved' : datasetState}
                  </span>
                  {jobStatus?.status && <span className="badge badge-low">job: {jobStatus.status}</span>}
                </div>
              </div>
              {uploadSession.missing_features.length > 0 && (
                <p style={{ fontSize: 12, color: '#dc2626', marginTop: 12 }}>
                  Missing features detected in upload: {uploadSession.missing_features.join(', ')}
                </p>
              )}
            </div>
          )}

          {error && (
            <div
              className="alert-box"
              style={{
                background: 'rgba(220,38,38,0.06)',
                border: '1px solid rgba(220,38,38,0.2)',
                color: '#dc2626',
                marginBottom: 18,
                borderRadius: 14,
              }}
            >
              <AlertCircle size={15} style={{ flexShrink: 0 }} />
              <p style={{ fontSize: 13 }}>{error}</p>
            </div>
          )}

          <div style={{ position: 'relative', minHeight: 600 }}>
            <div
              style={{
                display: stage === 'loading' ? 'none' : 'grid',
                gridTemplateColumns: 'minmax(0, 1fr) 360px',
                gap: 20,
                alignItems: 'start',
              }}
            >
              <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                <motion.div className="glass" style={{ padding: 24 }} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 18, gap: 12, flexWrap: 'wrap' }}>
                    <div>
                      <h3 className="section-title">Preview Stage</h3>
                      <p style={{ fontSize: 12, color: '#64748b', marginTop: 4 }}>
                        Missing values stay visible as — until you complete them.
                      </p>
                    </div>
                    <button onClick={resetWindow} className="btn-ghost">
                      <RotateCcw size={12} /> Reset
                    </button>
                  </div>

                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', minWidth: 680, fontSize: 12 }}>
                      <thead>
                        <tr>
                          <th style={tableHeadStyle}>Day</th>
                          {FIELDS.map(([field, label, unit]) => (
                            <th key={field} style={tableHeadStyle}>
                              {label}
                              <br />
                              <span style={{ color: '#cbd5e1', fontWeight: 400, textTransform: 'none', letterSpacing: 'normal' }}>{unit}</span>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {windowData.map((sample, dayIndex) => (
                          <tr key={`${sample.date}-${dayIndex}`} style={{ borderTop: '1px solid rgba(37,99,235,0.06)' }}>
                            <td style={{ padding: '8px 12px 8px 0', fontFamily: 'monospace', fontSize: 11, color: '#64748b' }}>
                              {getDayLabel(dayIndex)}
                            </td>
                            {FIELDS.map(([field]) => (
                              <td key={field} style={{ padding: '6px 8px 6px 0' }}>
                                <input
                                  type="number"
                                  value={sample[field] ?? ''}
                                  onChange={(event) => updateValue(dayIndex, field, event.target.value)}
                                  className="glass-input"
                                  placeholder="—"
                                  style={{ width: 82, textAlign: 'center' }}
                                />
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap', marginTop: 18 }}>
                    <button onClick={runAnalysis} className="btn-primary" disabled={loadingDataset || datasetState === 'waiting'}>
                      <Zap size={16} /> Run Analysis
                    </button>
                    {stage === 'results' && analysis && (
                      <button
                        onClick={downloadPdfReport}
                        disabled={isGeneratingPdf}
                        className="btn-primary"
                        style={{
                          background: isGeneratingPdf
                            ? 'linear-gradient(135deg, #94a3b8, #cbd5e1)'
                            : 'linear-gradient(135deg, #7c3aed, #6d28d9)',
                          cursor: isGeneratingPdf ? 'wait' : 'pointer',
                        }}
                      >
                        {isGeneratingPdf ? (
                          <><Loader2 size={16} style={{ animation: 'spin 1s linear infinite' }} /> Generating PDF...</>
                        ) : (
                          <><Download size={16} /> Download PDF Report</>
                        )}
                      </button>
                    )}
                    <p style={{ fontSize: 12, color: missingFieldCount === 0 ? '#059669' : '#d97706' }}>
                      {missingFieldCount === 0
                        ? 'Window is ready for analysis.'
                        : `${missingFieldCount} values are still missing in the preview window.`}
                    </p>
                  </div>
                  {pdfToast && (
                    <div
                      style={{
                        marginTop: 12,
                        padding: '10px 16px',
                        borderRadius: 10,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                        fontSize: 13,
                        fontWeight: 600,
                        background: pdfToast.type === 'success' ? 'rgba(5,150,105,0.08)' : 'rgba(220,38,38,0.08)',
                        border: `1px solid ${pdfToast.type === 'success' ? 'rgba(5,150,105,0.2)' : 'rgba(220,38,38,0.2)'}`,
                        color: pdfToast.type === 'success' ? '#059669' : '#dc2626',
                      }}
                    >
                      {pdfToast.type === 'success' ? <CheckCircle size={16} /> : <AlertCircle size={16} />}
                      {pdfToast.message}
                    </div>
                  )}
                </motion.div>

                <motion.div className="glass" style={{ padding: 24 }} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
                    <div className="accent-stripe" style={{ background: 'linear-gradient(180deg,#2563eb,#7c3aed)' }} />
                    <h3 className="section-title">Sensor Trends</h3>
                  </div>
                  <SensorTrendChart labels={chartLabels} datasets={chartDatasets} height={280} />
                </motion.div>

                {stage === 'results' && analysis?.trajectory_details && (
                  <motion.div className="glass" style={{ padding: 24 }} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
                      <div className="accent-stripe" style={{ background: 'linear-gradient(180deg,#0d9488,#2563eb)' }} />
                      <h3 className="section-title">Metric-Level Trends</h3>
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                      {Object.entries(analysis.trajectory_details.metrics).map(([metric, details]) => (
                        <div key={metric} className="glass glass-sm" style={{ padding: 14 }}>
                          <p className="label-text" style={{ textTransform: 'capitalize' }}>{metric.replace('_', ' ')}</p>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 8 }}>
                            <p style={{ fontSize: 16, fontWeight: 800, margin: 0 }}>{details.trend}</p>
                            <TrendingUp
                              size={14}
                              style={{
                                color: details.trend === 'Improving' ? '#22c55e' : details.trend === 'Declining' ? '#ef4444' : '#94a3b8',
                                transform: details.trend === 'Declining' ? 'rotate(180deg)' : 'none',
                              }}
                            />
                          </div>
                          <p style={{ fontSize: 11, color: '#64748b', marginTop: 6 }}>
                            Avg: {details.mean} | Slope: {details.slope > 0 ? '+' : ''}{details.slope}
                          </p>
                        </div>
                      ))}
                    </div>
                  </motion.div>
                )}
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                {stage === 'results' && analysis ? (
                  <>
                    <AnomalyAlert
                      risk_level={analysis.risk_level}
                      anomaly_score={analysis.anomaly_score}
                      pattern={analysis.pattern}
                      cluster_id={analysis.cluster_id}
                      visible
                    />

                    <div className="glass" style={{ padding: 22 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
                        <div className="accent-stripe" style={{ background: 'linear-gradient(180deg,#7c3aed,#ec4899)' }} />
                        <h3 className="section-title">Result Summary</h3>
                      </div>
                      <div style={{ display: 'grid', gap: 12 }}>
                        {[
                          ['Model', analysis.model || 'Unavailable'],
                          ['Cluster', `#${analysis.cluster_id}`],
                          ['Estimated K', analysis.k != null ? String(analysis.k) : '—'],
                          ['Silhouette', analysis.silhouette != null ? analysis.silhouette.toFixed(3) : '—'],
                          ['Anomaly Score', `${(analysis.anomaly_score * 100).toFixed(1)}%`],
                          ['Trajectory', analysis.trajectory_details?.overall || '—'],
                        ].map(([label, value]) => (
                          <div key={label} style={{ display: 'flex', justifyContent: 'space-between', gap: 12, paddingBottom: 10, borderBottom: '1px solid rgba(37,99,235,0.07)' }}>
                            <p className="label-text">{label}</p>
                            <p style={{ fontSize: 13, fontWeight: 700, color: '#0f172a', textAlign: 'right' }}>{value}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    {analysis.clusters?.cluster_summary?.length ? (
                      <div className="glass" style={{ padding: 22 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
                          <div className="accent-stripe" style={{ background: 'linear-gradient(180deg,#2563eb,#0ea5e9)' }} />
                          <h3 className="section-title">Cluster Projection</h3>
                        </div>
                        
                        {/* Gemini Cluster Insight */}
                        {isExplaining ? (
                           <div style={{ background: 'linear-gradient(to right, rgba(37,99,235,0.05), rgba(124,58,237,0.05))', borderRadius: 12, padding: 16, marginBottom: 16, border: '1px solid rgba(124,58,237,0.1)', display: 'flex', alignItems: 'center', gap: 12 }}>
                              <Loader2 size={16} color="#7c3aed" style={{ animation: 'spin 1s linear infinite' }} />
                              <p style={{ fontSize: 13, color: '#64748b' }}>Generating AI cluster insights...</p>
                           </div>
                        ) : clusterExplanation ? (
                           <div style={{ background: 'linear-gradient(to right, rgba(37,99,235,0.05), rgba(124,58,237,0.05))', borderRadius: 12, padding: 16, marginBottom: 16, border: '1px solid rgba(124,58,237,0.1)' }}>
                              <p style={{ fontSize: 13, fontWeight: 700, color: '#4f46e5', marginBottom: 4 }}>
                                 ✨ AI Insight: {clusterExplanation.label}
                              </p>
                              <p style={{ fontSize: 13, color: '#334155' }}>
                                 {clusterExplanation.summary}
                              </p>
                           </div>
                        ) : null}
                        
                        <div style={{ marginTop: 24 }}>
                           <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12 }}>
                              <div className="accent-stripe" style={{ background: 'linear-gradient(180deg,#0ea5e9,#2563eb)' }} />
                              <h3 className="section-title">Cluster Distribution</h3>
                           </div>
                           <div style={{ height: 360 }}>
                              <ClusterScatter
                                 data={clusterScatterData}
                                 highlightPoint={{ x: analysis.pca_x, y: analysis.pca_y }}
                              />
                           </div>
                        </div>
                        
                        {/* Gemini Anomaly Insight */}
                        {isExplaining ? (
                           <div style={{ background: 'rgba(245,158,11,0.05)', borderRadius: 12, padding: 16, marginTop: 24, border: '1px solid rgba(245,158,11,0.2)', display: 'flex', alignItems: 'center', gap: 12 }}>
                              <Loader2 size={16} color="#d97706" style={{ animation: 'spin 1s linear infinite' }} />
                              <p style={{ fontSize: 13, color: '#64748b' }}>Generating AI anomaly recommendations...</p>
                           </div>
                        ) : anomalyExplanation ? (
                           <div style={{ background: 'rgba(245,158,11,0.05)', borderRadius: 12, padding: 16, marginTop: 24, border: '1px solid rgba(245,158,11,0.2)' }}>
                              <p style={{ fontSize: 13, fontWeight: 700, color: '#d97706', marginBottom: 4 }}>
                                 💡 Anomaly Recommendation
                              </p>
                              <p style={{ fontSize: 13, color: '#334155', marginBottom: 8 }}>
                                 {anomalyExplanation.summary}
                              </p>
                              <p style={{ fontSize: 13, color: '#047857', fontWeight: 600 }}>
                                 Action: {anomalyExplanation.recommendation}
                              </p>
                           </div>
                        ) : null}

                      </div>
                    ) : null}
                  </>
                ) : (
                  <div className="glass" style={{ padding: 52, textAlign: 'center', borderStyle: 'dashed', borderColor: 'rgba(37,99,235,0.2)' }}>
                    {loadingDataset || datasetState === 'waiting' ? (
                      <>
                        <Loader2 size={40} color="#2563eb" style={{ margin: '0 auto 16px', animation: 'spin 1s linear infinite' }} />
                        <p style={{ fontSize: 14, fontWeight: 700, color: '#2563eb' }}>Preparing uploaded dataset</p>
                        <p style={{ fontSize: 12, color: '#64748b', marginTop: 8 }}>
                          The analysis workspace will refresh as soon as the backend finishes processing.
                        </p>
                      </>
                    ) : (
                      <>
                        <Activity size={42} color="#2563eb" style={{ margin: '0 auto 16px', opacity: 0.2 }} />
                        <p style={{ fontSize: 14, fontWeight: 700, color: '#94a3b8' }}>Results will appear here</p>
                        <p style={{ fontSize: 12, color: '#cbd5e1', marginTop: 8 }}>
                          Submit the preview window to see cluster, anomaly, and trajectory outputs.
                        </p>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>

            {stage === 'loading' && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                style={{
                  position: 'absolute',
                  inset: 0,
                  background: 'rgba(255,255,255,0.72)',
                  backdropFilter: 'blur(10px)',
                  borderRadius: 24,
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  zIndex: 20,
                }}
              >
                <Loader2 size={34} color="#2563eb" style={{ animation: 'spin 1s linear infinite' }} />
                <p style={{ fontSize: 20, fontWeight: 800, color: '#1e293b', marginTop: 24 }}>{LOADING_STEPS[loadingStep]}</p>
                <div style={{ width: 240, height: 6, background: '#e2e8f0', borderRadius: 3, marginTop: 20, overflow: 'hidden' }}>
                  <motion.div
                    animate={{ width: `${((loadingStep + 1) / LOADING_STEPS.length) * 100}%` }}
                    style={{ height: '100%', background: 'linear-gradient(90deg, #2563eb, #7c3aed)' }}
                  />
                </div>
              </motion.div>
            )}
          </div>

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
                    The backend is offline, so analysis cannot run right now.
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

const tableHeadStyle: React.CSSProperties = {
  textAlign: 'left',
  paddingBottom: 10,
  paddingRight: 8,
  fontSize: 10,
  fontWeight: 600,
  letterSpacing: '.1em',
  textTransform: 'uppercase',
  color: '#94a3b8',
  whiteSpace: 'nowrap',
  borderBottom: '1px solid rgba(37,99,235,0.08)',
}
