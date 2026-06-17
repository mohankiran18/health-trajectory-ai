import React, { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { exploreApi } from '../../utils/exploreApi';
import { MetricsPanel, MetricItem, MetricQuality } from './MetricsPanel';
import { InsightsPanel } from './InsightsPanel';
import { ParameterControl } from './ParameterControl';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

export const HierarchicalView: React.FC = () => {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [linkage, setLinkage] = useState('ward');
    const [nClusters, setNClusters] = useState(3);
    const [debouncedParams, setDebouncedParams] = useState({ linkage: 'ward', nClusters: 3 });

    useEffect(() => {
        const timer = setTimeout(() => setDebouncedParams({ linkage, nClusters }), 500);
        return () => clearTimeout(timer);
    }, [linkage, nClusters]);

    useEffect(() => {
        setLoading(true);
        exploreApi.getHierarchical(debouncedParams.linkage, debouncedParams.nClusters).then((res) => {
            setData(res);
            setLoading(false);
        }).catch(console.error);
    }, [debouncedParams]);

    const renderContent = () => {
        if (!data) return null;

        const sil = data.metrics.silhouette;
        let silQuality: MetricQuality = 'poor';
        if (sil > 0.5) silQuality = 'good';
        else if (sil > 0.25) silQuality = 'moderate';

        const metrics: MetricItem[] = [
            { 
                label: 'Silhouette Score', 
                value: sil?.toFixed(3) || 'N/A',
                quality: silQuality,
                tooltip: 'Measures how similar an object is to its own cluster compared to other clusters.'
            },
            { 
                label: 'Davies-Bouldin', 
                value: data.metrics.davies_bouldin?.toFixed(3) || 'N/A',
                tooltip: 'Measures average similarity between clusters. Lower is better.'
            },
            {
                label: 'Linkage',
                value: debouncedParams.linkage,
                tooltip: 'Distance metric between sets of observations.'
            },
            {
                label: 'Cut Clusters',
                value: debouncedParams.nClusters,
                tooltip: 'Number of clusters returned by cutting the dendrogram.'
            }
        ];

        const dendroTraces: any[] = [];
        if (data.dendrogram) {
            const { icoord, dcoord, color_list } = data.dendrogram;
            for (let i = 0; i < icoord.length; i++) {
                dendroTraces.push({
                    x: icoord[i],
                    y: dcoord[i],
                    mode: 'lines',
                    type: 'scatter',
                    line: { color: color_list[i], width: 2 },
                    hoverinfo: 'none',
                    showlegend: false
                });
            }
        }

        return (
            <div className={`space-y-6 transition-opacity duration-300 ${loading ? 'opacity-50' : 'opacity-100'}`}>
                <MetricsPanel metrics={metrics} />
                
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
                        <Plot
                            data={dendroTraces}
                            layout={{ 
                                title: { text: `Dendrogram (${debouncedParams.linkage})` },
                                autosize: true, 
                                margin: { t: 40, b: 20, l: 40, r: 10 },
                                paper_bgcolor: 'rgba(0,0,0,0)',
                                plot_bgcolor: 'rgba(0,0,0,0)',
                                xaxis: { showticklabels: false, title: { text: 'Data Points' } },
                                yaxis: { title: { text: 'Distance' } }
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
                                    x: data.scatter.x,
                                    y: data.scatter.y,
                                    mode: 'markers',
                                    type: 'scatter',
                                    name: 'Data Points',
                                    marker: { 
                                        color: data.scatter.cluster, 
                                        colorscale: 'Portland',
                                        size: 6,
                                        opacity: 0.8
                                    }
                                }
                            ]}
                            layout={{ 
                                title: { text: `Cut Projection (k=${debouncedParams.nClusters})` },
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
                </div>
            </div>
        );
    };

    return (
        <div className="animate-in fade-in duration-500">
            <ParameterControl title="Hyperparameters" description="Adjust Linkage method and number of cut clusters.">
                <div className="flex flex-col sm:flex-row gap-6">
                    <div className="flex items-center gap-3">
                        <label className="text-sm font-medium text-slate-700">Linkage</label>
                        <select 
                            value={linkage} 
                            onChange={(e) => setLinkage(e.target.value)}
                            className="bg-slate-50 border border-slate-300 text-slate-900 text-sm rounded-lg focus:ring-blue-500 focus:border-blue-500 block p-2"
                        >
                            <option value="ward">Ward</option>
                            <option value="complete">Complete</option>
                            <option value="average">Average</option>
                            <option value="single">Single</option>
                        </select>
                    </div>
                    <div className="flex items-center gap-3">
                        <label className="text-sm font-medium text-slate-700 w-24">Clusters: {nClusters}</label>
                        <input 
                            type="range" min="2" max="8" step="1" 
                            value={nClusters} onChange={(e) => setNClusters(parseInt(e.target.value))}
                            className="w-24 accent-blue-600"
                        />
                    </div>
                </div>
            </ParameterControl>

            {!data && loading ? <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div> : renderContent()}

            <InsightsPanel 
                title="Hierarchical Clustering"
                description="Builds a hierarchy of clusters. The dendrogram visualizes the tree of merges, showing how individual data points are grouped together into larger clusters based on their distance."
                whenToUse="When you need to understand the hierarchical relationship or taxonomy between data points, or when you don't know the optimal number of clusters in advance."
                advantages="Outputs a rich visual hierarchy (dendrogram) and does not require pre-specifying K."
                limitations="Computationally expensive (O(n³)), difficult to scale to large datasets, and decisions (merges/splits) cannot be undone."
            />
        </div>
    );
};
