import axios, { AxiosError, AxiosRequestConfig } from 'axios'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000'

export const api = axios.create({
  baseURL: API_URL,
  timeout: 20000,
})
const ACTION_TIMEOUT = 60000
const MAX_RETRIES = 2

const USER_ID_KEY = 'health_trajectory_user_id'

function getUserId(): string {
  if (typeof window === 'undefined') {
    return 'anonymous'
  }

  let current = window.localStorage.getItem(USER_ID_KEY)
  if (!current) {
    current = `user_${Math.random().toString(36).slice(2, 10)}_${Date.now()}`
    window.localStorage.setItem(USER_ID_KEY, current)
  }
  return current
}

api.interceptors.request.use((config) => {
  if (typeof window !== 'undefined') {
    config.headers.set('X-User-Id', getUserId())
  }
  return config
})

function shouldRetry(error: unknown): boolean {
  const axiosError = error as AxiosError
  if (!axiosError) return false
  if (axiosError.code === 'ECONNABORTED') return true
  if (!axiosError.response) return true
  return axiosError.response.status >= 500
}

async function requestWithRetry<T>(config: AxiosRequestConfig, retries = MAX_RETRIES): Promise<T> {
  let lastError: unknown
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const response = await api.request<T>(config)
      return response.data
    } catch (error) {
      lastError = error
      if (attempt === retries || !shouldRetry(error)) {
        throw error
      }
      await new Promise((resolve) => setTimeout(resolve, 400 * (attempt + 1)))
    }
  }
  throw lastError
}

export interface DailySample {
  user_id: string
  date: string
  TotalSteps: number
  Calories: number
  VeryActiveMinutes: number
  SedentaryMinutes: number
  TotalMinutesAsleep: number
  hr_mean: number
  hr_std: number
}

export interface UploadWarning {
  type: string
  field?: string
  message: string
  severity: string
}

export interface QualityMetrics {
  score: number
  missing_pct: number
  invalid_pct: number
  imputed_pct: number
  rows: number
  evaluated_fields: number
}

export interface UploadResponse {
  status: string
  job_id?: string
  upload_id: string
  upload_timestamp: string
  dataset_id: string
  dataset_version: number
  schema_version: string
  session_id?: string
  filename: string
  rows_processed: number
  unique_users: number
  anomalies_detected: number
  columns: string[]
  preview: Record<string, unknown>[]
  message: string
  mapping_logs?: string[]
  warnings?: UploadWarning[]
  warnings_count: number
  data_quality_score: number
  capabilities: Record<string, boolean>
  missing_features: string[]
  quality_metrics?: QualityMetrics
  upload_path?: string
  processed_path?: string | null
  feature_path?: string | null
  details?: Array<Record<string, unknown>>
}

export interface UploadStatusResponse {
  job_id: string
  upload_id: string
  dataset_id: string
  dataset_version: number
  status: 'queued' | 'processing' | 'completed' | 'failed'
  filename: string
  processed_path?: string | null
  feature_path?: string | null
  rows_processed?: number | null
  unique_users?: number | null
  warnings_count?: number | null
  quality_score?: number | null
  anomalies_detected?: number | null
  error_message?: string | null
  created_at?: string | null
  started_at?: string | null
  finished_at?: string | null
}

export interface ClusterSummary extends Record<string, unknown> {
  cluster: number
  size: number
  avg_steps?: number | null
  avg_calories?: number | null
  avg_sleep?: number | null
  avg_hr?: number | null
}

export interface TrajectoryDetails {
  overall: string
  metrics: Record<
    string,
    {
      trend: string
      slope: number
      mean: number
    }
  >
}

export interface AnomalyResult {
  is_anomaly: boolean
  anomaly_score: number
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH'
  pattern: string
  cluster_id: number
  pca_x: number
  pca_y: number
  method_agreement?: boolean
  if_score?: number
  ae_score?: number
  dense_score?: number
  lstm_score?: number
  ensemble_score?: number
  source_type?: string
  temporal_confirmed?: boolean
  clusters?: {
    labels: number[]
    distribution?: Record<string, number>
    cluster_summary: ClusterSummary[]
  }
  cluster_labels?: number[]
  silhouette?: number
  model?: string
  k?: number
  pca_components?: number
  features_used?: string[]
  trajectory_details?: TrajectoryDetails
}

export interface ScatterData {
  method: string
  x: number[]
  y: number[]
  labels: number[]
  anomalies: boolean[]
  anomaly_scores: number[]
  distribution: Record<string, number>
  k: number
  dataset_id?: string
  dataset_version?: number
  cluster_summary?: ClusterSummary[]
  metrics?: {
    silhouette?: number | null
    davies_bouldin?: number | null
    imbalance_ratio?: number
    collapse_detected?: boolean
    requested_k?: number
    effective_k?: number
    collapse_prevented?: boolean
  }
  windows?: Array<Record<string, unknown>>
}

export interface DashboardStats {
  dataset_users: number
  total_users: number
  clusters_found: number
  best_silhouette: number
  training_anomalies: number
  anomalies: number
  anomaly_rate: number
  runtime_anomalies: number
}

export interface UploadedDatasetResponse {
  status: string
  job_id?: string
  dataset_id: string
  dataset_version?: number
  total_rows?: number
  returned_rows?: number
  samples?: Record<string, unknown>[]
  columns?: string[]
  quality_score?: number
  warnings_count?: number
  anomalies_detected?: number
}

export interface ExplainClusterResponse {
  cluster_id: number
  explanation: {
    label: string
    summary: string
  }
}

export interface ExplainAnomalyResponse {
  anomaly_score: number
  explanation: {
    summary: string
    recommendation: string
  }
}

export async function uploadData(
  file: File,
  onUploadProgress?: (progressEvent: unknown) => void,
): Promise<UploadResponse> {
  const form = new FormData()
  form.append('file', file)
  return requestWithRetry<UploadResponse>({
    url: '/upload_data',
    method: 'post',
    data: form,
    onUploadProgress,
    timeout: ACTION_TIMEOUT,
  })
}

export async function getUploadStatus(jobId: string): Promise<UploadStatusResponse> {
  const response = await api.request<UploadStatusResponse>({
    url: '/upload_status',
    method: 'get',
    params: { job_id: jobId },
  })
  return response.data
}

export async function analyzeTrajectory(window: DailySample[]): Promise<AnomalyResult> {
  return requestWithRetry<AnomalyResult>({
    url: '/analyze_trajectory',
    method: 'post',
    data: { window },
    timeout: ACTION_TIMEOUT,
  })
}

export async function explainCluster(clusterId: number, clusterStats: Record<string, unknown>): Promise<ExplainClusterResponse> {
  return requestWithRetry<ExplainClusterResponse>({
    url: '/cluster/explain',
    method: 'post',
    data: { cluster_id: clusterId, cluster_stats: clusterStats },
    timeout: ACTION_TIMEOUT,
  })
}

export async function explainAnomaly(anomalyScore: number, features: Record<string, unknown>, riskLevel: string): Promise<ExplainAnomalyResponse> {
  return requestWithRetry<ExplainAnomalyResponse>({
    url: '/anomaly/explain',
    method: 'post',
    data: { anomaly_score: anomalyScore, features, risk_level: riskLevel },
    timeout: ACTION_TIMEOUT,
  })
}

export async function getUploadedDataset(datasetId: string, limit = 500): Promise<UploadedDatasetResponse> {
  const response = await api.request<UploadedDatasetResponse>({
    url: '/get_uploaded_dataset',
    method: 'get',
    params: { dataset_id: datasetId, limit },
    validateStatus: (status) => status >= 200 && status < 300,
  })
  return response.data
}

export async function getScatter(
  method = 'pca',
  options?: { datasetId?: string; sessionId?: string },
): Promise<ScatterData> {
  const response = await api.request<ScatterData>({
    url: '/get_scatter',
    method: 'get',
    params: { method, dataset_id: options?.datasetId, session_id: options?.sessionId },
  })
  return response.data
}

export async function getDashboardStats(): Promise<DashboardStats> {
  const response = await api.request<DashboardStats>({ url: '/dashboard_stats', method: 'get' })
  return response.data
}

export async function getModelSummary() {
  const response = await api.request({ url: '/model_summary', method: 'get' })
  return response.data
}

export async function getClusterEval() {
  const response = await api.request({ url: '/cluster_eval', method: 'get' })
  return response.data
}

export async function pingHealth(): Promise<{ status: string; models_loaded?: boolean; feature_dims?: number }> {
  const response = await api.request<{ status: string; models_loaded?: boolean; feature_dims?: number }>({
    url: '/health',
    method: 'get',
    timeout: 5000,
  })
  return response.data
}

export interface ReportRequestPayload {
  is_anomaly: boolean
  anomaly_score: number
  risk_level: string
  pattern: string
  cluster_id: number
  pca_x: number
  pca_y: number
  anomaly_scores: {
    if_score?: number | null
    dense_score?: number | null
    lstm_score?: number | null
    ensemble_score?: number | null
    method_agreement?: boolean | null
    temporal_confirmed?: boolean | null
  }
  trajectory_details?: TrajectoryDetails | null
  cluster_summary: ClusterSummary[]
  silhouette?: number | null
  model?: string | null
  k?: number | null
  pca_components?: number | null
  features_used: string[]
  window_data: DailySample[]
  dataset_id?: string | null
  source_type?: string | null
  cluster_explanation?: { label: string; summary: string } | null
  anomaly_explanation?: { summary: string; recommendation: string } | null
}

export async function generateReport(payload: ReportRequestPayload): Promise<void> {
  const response = await api.request({
    url: '/generate_report',
    method: 'post',
    data: payload,
    responseType: 'blob',
    timeout: 120000,
  })

  const blob = new Blob([response.data], { type: 'application/pdf' })
  const url = window.URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url

  const disposition = response.headers['content-disposition']
  let filename = 'HealthTraj_Report.pdf'
  if (disposition) {
    const match = disposition.match(/filename="?([^"]+)"?/)
    if (match?.[1]) filename = match[1]
  }

  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  window.URL.revokeObjectURL(url)
}
