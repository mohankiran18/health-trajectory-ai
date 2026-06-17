import React, { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { exploreApi } from '../../utils/exploreApi';
import { MetricsPanel, MetricItem, MetricQuality } from './MetricsPanel';
import { InsightsPanel } from './InsightsPanel';
import { ParameterControl } from './ParameterControl';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

export const KMeansView: React.FC = () => {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [k, setK] = useState(3);
    const [debouncedK, setDebouncedK] = useState(3);

    // Debounce the slider input
    useEffect(() => {
        const timer = setTimeout(() => setDebouncedK(k), 500);
        return () => clearTimeout(timer);
    }, [k]);

    useEffect(() => {
        setLoading(true);
        exploreApi.getKMeans(debouncedK).then((res) => {
            setData(res);
            setLoading(false);
        }).catch(console.error);
    }, [debouncedK]);

    const renderContent = () => {
        if (!data) return null;

        const sil = data.metrics.silhouette;
        const silQuality: MetricQuality = sil > 0.5 ? 'good' : (sil > 0.25 ? 'moderate' : 'poor');

        const metrics: MetricItem[] = [
            { 
                label: 'Selected K', 
                value: k, 
                tooltip: 'The number of clusters currently enforced.' 
            },
            { 
                label: 'Silhouette Score', 
                value: sil?.toFixed(3) || 'N/A', 
                quality: silQuality,
                tooltip: 'Measures how similar an object is to its own cluster compared to other clusters. Range: [-1, 1]. Higher is better.' 
            },
            { 
                label: 'Calinski-Harabasz', 
                value: data.metrics.calinski_harabasz?.toFixed(1) || 'N/A',
                tooltip: 'Variance ratio criterion. Higher score indicates better defined clusters.' 
            },
            { 
                label: 'Davies-Bouldin', 
                value: data.metrics.davies_bouldin?.toFixed(3) || 'N/A',
                tooltip: 'Measures average similarity between clusters. Lower is better (0 is optimal).' 
            },
        ];

        return (
            <div className={`space-y-6 transition-opacity duration-300 ${loading ? 'opacity-50' : 'opacity-100'}`}>
                <MetricsPanel metrics={metrics} />
                
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
                        <Plot
                            data={[
                                {
                                    x: data.scatter.x,
                                    y: data.scatter.y,
                                    mode: 'markers',
                                    type: 'scatter',
                                    name: 'Data Points',
                                    marker: { 
                                        color: data.scatter.cluster, 
                                        colorscale: 'Viridis',
                                        size: 6,
                                        opacity: 0.7
                                    }
                                },
                                {
                                    x: data.centroids.x,
                                    y: data.centroids.y,
                                    mode: 'markers',
                                    type: 'scatter',
                                    name: 'Centroids',
                                    marker: {
                                        color: 'black',
                                        symbol: 'x',
                                        size: 12,
                                        line: { color: 'white', width: 2 }
                                    }
                                }
                            ]}
                            layout={{ 
                                title: { text: `K-Means Projection (K=${debouncedK})` },
                                autosize: true, 
                                margin: { t: 40, b: 30, l: 30, r: 10 },
                                paper_bgcolor: 'rgba(0,0,0,0)',
                                plot_bgcolor: 'rgba(0,0,0,0)'
                            }}
                            useResizeHandler={true}
                            style={{ width: '100%', height: '400px' }}
                            config={{ responsive: true, displayModeBar: false }}
                        />
                    </div>

                    <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
                        <Plot
                            data={[
                                {
                                    x: data.elbow.k,
                                    y: data.elbow.inertia,
                                    mode: 'lines+markers',
                                    type: 'scatter',
                                    name: 'Inertia',
                                    line: { color: '#2563eb', width: 3 },
                                    marker: { size: 8 }
                                }
                            ]}
                            layout={{ 
                                title: { text: 'Elbow Method (K vs Inertia)' },
                                autosize: true,
                                margin: { t: 40, b: 40, l: 50, r: 20 },
                                xaxis: { title: { text: 'Number of Clusters (K)' } },
                                yaxis: { title: { text: 'Inertia' } },
                                paper_bgcolor: 'rgba(0,0,0,0)',
                                plot_bgcolor: 'rgba(0,0,0,0)',
                                shapes: [
                                    {
                                        type: 'line',
                                        x0: debouncedK, y0: 0, x1: debouncedK, y1: 1,
                                        yref: 'paper',
                                        line: { color: '#ef4444', width: 2, dash: 'dash' }
                                    }
                                ]
                            }}
                            useResizeHandler={true}
                            style={{ width: '100%', height: '400px' }}
                            config={{ responsive: true, displayModeBar: false }}
                        />
                    </div>
                </div>
            </div>
        );
    };

    return (
        <div className="animate-in fade-in duration-500">
            <ParameterControl title="Hyperparameters" description="Adjust K to see how the model and metrics react instantly.">
                <div className="flex items-center gap-3">
                    <label className="text-sm font-medium text-slate-700">Clusters (K): {k}</label>
                    <input 
                        type="range" 
                        min="2" 
                        max="8" 
                        step="1" 
                        value={k} 
                        onChange={(e) => setK(parseInt(e.target.value))}
                        className="w-32 accent-blue-600"
                    />
                </div>
            </ParameterControl>

            {!data && loading ? <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div> : renderContent()}

            <InsightsPanel 
                title="K-Means Clustering"
                description="Partitions data into K distinct, non-overlapping clusters by minimizing the variance within each cluster. Centroids represent the mean of the points in the cluster."
                whenToUse="When you expect clusters to be roughly spherical and similarly sized, and you have a clear idea of how many segments (K) you want to find."
                advantages="Fast, scalable to large datasets, and easy to interpret the centroids."
                limitations="Assumes spherical clusters, sensitive to outliers and initial centroid placement. Requires K to be specified beforehand (hence the elbow method)."
            />
        </div>
    );
};
