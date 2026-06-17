import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import Head from 'next/head'
import { BarChart2 } from 'lucide-react'

import ClusterScatter from '../components/ClusterScatter'
import DashboardLayout from '../components/DashboardLayout'
import { ScatterData, getScatter } from '../utils/api'
import { generateClusterColorsSolid, getClusterDistribution, getUniqueClusters, validateScatterData } from '../utils/clusters'

function buildClusterDescriptions(clusterIds: number[], colors: string[], distribution: Record<number, number>) {
  return clusterIds.map((clusterId, index) => ({
    id: clusterId,
    color: colors[index] ?? '#64748b',
    windows: distribution[clusterId] ?? 0,
  }))
}

export default function ClustersPage() {
  const [data, setData] = useState<ScatterData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setLoading(true)
    setError(null)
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
      .catch((err: any) => setError(err?.message || 'Unable to load cluster scatter data.'))
      .finally(() => setLoading(false))
  }, [])

  const safeData = useMemo(() => validateScatterData(data), [data])
  const clusterIds = useMemo(() => (safeData ? getUniqueClusters(safeData.labels) : []), [safeData])
  const distribution = useMemo(() => (safeData ? getClusterDistribution(safeData.labels) : {}), [safeData])
  const colors = useMemo(() => generateClusterColorsSolid(clusterIds.length), [clusterIds.length])
  const clusterCards = useMemo(() => buildClusterDescriptions(clusterIds, colors, distribution), [clusterIds, colors, distribution])

  return (
    <>
      <Head>
        <title>HealthTraj AI | Clusters</title>
      </Head>

      <div className="bg-gradient-animated" />
      <div className="dot-grid" />
      <div className="blob blob-1" />
      <div className="blob blob-2" />

      <DashboardLayout>
        <div style={{ padding: '32px 32px 48px' }}>
          <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} style={{ marginBottom: 24 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <BarChart2 size={13} color="#2563eb" />
              <p className="label-text">Cluster Visualization</p>
            </div>
            <h1 className="page-title grad-underline">
              <span className="grad-text">Health Behavior Clusters</span>
            </h1>
            <p style={{ fontSize: 13, color: '#64748b', marginTop: 6 }}>
              PCA projection of rolling 7-day windows from the latest processed upload using adaptive clustering.
            </p>
          </motion.div>

          {error && (
            <div className="alert-box" style={{ background: 'rgba(220,38,38,0.05)', border: '1px solid rgba(220,38,38,0.2)', color: '#dc2626', borderRadius: 14, marginBottom: 18 }}>
              <p style={{ fontSize: 13 }}>{error}</p>
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 320px', gap: 16, alignItems: 'start' }}>
            <div>
              {loading ? (
                <div className="glass" style={{ height: 385, padding: 22 }}>
                  <div className="shimmer" style={{ width: '100%', height: '100%' }} />
                </div>
              ) : (
                <ClusterScatter data={data} title="PCA Cluster Projection" />
              )}
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <p className="label-text" style={{ marginBottom: 4 }}>
                Dynamic Cluster Legend ({clusterIds.length || 0})
              </p>
              {safeData?.metrics && (
                <div className="glass glass-sm" style={{ padding: 14 }}>
                  <p className="label-text" style={{ marginBottom: 8 }}>Clustering Metrics</p>
                  <div style={{ fontSize: 12, color: '#475569', display: 'grid', gap: 6 }}>
                    <div>Effective k: {safeData.metrics.effective_k ?? safeData.k ?? '—'}</div>
                    <div>Silhouette: {safeData.metrics.silhouette ?? '—'}</div>
                    <div>Davies-Bouldin: {safeData.metrics.davies_bouldin ?? '—'}</div>
                    <div>Imbalance: {safeData.metrics.imbalance_ratio ?? '—'}</div>
                  </div>
                </div>
              )}

              {loading ? (
                Array.from({ length: 4 }).map((_, index) => (
                  <div key={index} className="shimmer" style={{ height: 72, borderRadius: 14 }} />
                ))
              ) : clusterCards.length === 0 ? (
                <div className="glass" style={{ padding: 24, textAlign: 'center', color: '#94a3b8' }}>
                  No cluster data available.
                </div>
              ) : (
                clusterCards.map((cluster, index) => (
                  <motion.div
                    key={cluster.id}
                    className="glass glass-lift"
                    style={{ padding: '14px 16px', display: 'flex', alignItems: 'flex-start', gap: 12 }}
                    initial={{ opacity: 0, x: 14 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: index * 0.06 }}
                  >
                    <div
                      style={{
                        width: 36,
                        height: 36,
                        borderRadius: 10,
                        background: `${cluster.color}18`,
                        border: `1px solid ${cluster.color}44`,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        color: cluster.color,
                        fontWeight: 800,
                        flexShrink: 0,
                      }}
                    >
                      {cluster.id}
                    </div>
                    <div>
                      <p style={{ fontWeight: 700, fontSize: 13, color: '#0f172a' }}>Cluster {cluster.id}</p>
                      <p style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>
                        {cluster.windows.toLocaleString()} windows in the reference projection
                      </p>
                    </div>
                  </motion.div>
                ))
              )}
            </div>
          </div>
        </div>
      </DashboardLayout>
    </>
  )
}
