import React, { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { exploreApi } from '../../utils/exploreApi';
import { MetricsPanel, MetricItem, MetricQuality } from './MetricsPanel';
import { InsightsPanel } from './InsightsPanel';
import { ParameterControl } from './ParameterControl';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

export const DBSCANView: React.FC = () => {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [eps, setEps] = useState(1.45);
    const [minSamples, setMinSamples] = useState(6);
    const [debouncedParams, setDebouncedParams] = useState({ eps: 1.45, minSamples: 6 });

    useEffect(() => {
        const timer = setTimeout(() => setDebouncedParams({ eps, minSamples }), 500);
        return () => clearTimeout(timer);
    }, [eps, minSamples]);

    useEffect(() => {
        setLoading(true);
        exploreApi.getDBSCAN(debouncedParams.eps, debouncedParams.minSamples).then((res) => {
            setData(res);
            setLoading(false);
        }).catch(console.error);
    }, [debouncedParams]);

    const renderContent = () => {
        if (!data) return null;

        const noiseCount = data.metrics.noise_points;
        const totalCount = data.scatter.cluster.length;
        const noisePct = (noiseCount / totalCount) * 100;
        
        let noiseQuality: MetricQuality = 'moderate';
        if (noisePct < 5) noiseQuality = 'good';
        else if (noisePct > 20) noiseQuality = 'poor';

        const metrics: MetricItem[] = [
            { 
                label: 'Clusters Found', 
                value: data.metrics.clusters,
                tooltip: 'Number of dense regions identified as distinct clusters.'
            },
            { 
                label: 'Noise Points', 
                value: noiseCount, 
                description: `${noisePct.toFixed(1)}% of total data`,
                quality: noiseQuality,
                tooltip: 'Points that do not belong to any cluster (outliers).'
            },
            {
                label: 'Epsilon (eps)',
                value: debouncedParams.eps.toFixed(2),
                tooltip: 'Maximum distance between two samples for them to be considered as in the same neighborhood.'
            },
            {
                label: 'Min Samples',
                value: debouncedParams.minSamples,
                tooltip: 'The number of samples in a neighborhood for a point to be considered as a core point.'
            }
        ];

        const coreX: number[] = [];
        const coreY: number[] = [];
        const coreC: number[] = [];
        const noiseX: number[] = [];
        const noiseY: number[] = [];

        data.scatter.cluster.forEach((c: number, i: number) => {
            if (c === -1) {
                noiseX.push(data.scatter.x[i]);
                noiseY.push(data.scatter.y[i]);
            } else {
                coreX.push(data.scatter.x[i]);
                coreY.push(data.scatter.y[i]);
                coreC.push(c);
            }
        });

        return (
            <div className={`space-y-6 transition-opacity duration-300 ${loading ? 'opacity-50' : 'opacity-100'}`}>
                <MetricsPanel metrics={metrics} />
                
                <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
                    <Plot
                        data={[
                            {
                                x: coreX,
                                y: coreY,
                                mode: 'markers',
                                type: 'scatter',
                                name: 'Core & Border Points',
                                marker: { 
                                    color: coreC, 
                                    colorscale: 'Viridis',
                                    size: 8,
                                    line: { color: 'white', width: 0.5 }
                                }
                            },
                            {
                                x: noiseX,
                                y: noiseY,
                                mode: 'markers',
                                type: 'scatter',
                                name: 'Noise (-1)',
                                marker: { 
                                    color: '#94a3b8', 
                                    size: 5,
                                    symbol: 'x'
                                }
                            }
                        ]}
                        layout={{ 
                            title: { text: `DBSCAN Density Clustering (eps=${debouncedParams.eps.toFixed(2)}, min_samples=${debouncedParams.minSamples})` },
                            autosize: true, 
                            margin: { t: 40, b: 30, l: 30, r: 10 },
                            paper_bgcolor: 'rgba(0,0,0,0)',
                            plot_bgcolor: 'rgba(0,0,0,0)',
                            legend: { orientation: 'h', y: -0.1 }
                        }}
                        useResizeHandler={true}
                        style={{ width: '100%', height: '550px' }}
                        config={{ responsive: true, displayModeBar: false }}
                    />
                </div>
            </div>
        );
    };

    return (
        <div className="animate-in fade-in duration-500">
            <ParameterControl title="Hyperparameters" description="Adjust Eps and Min Samples to control cluster density definitions.">
                <div className="flex flex-col sm:flex-row gap-6">
                    <div className="flex items-center gap-3">
                        <label className="text-sm font-medium text-slate-700 w-12">Eps: {eps.toFixed(2)}</label>
                        <input 
                            type="range" min="0.1" max="5.0" step="0.05" 
                            value={eps} onChange={(e) => setEps(parseFloat(e.target.value))}
                            className="w-24 accent-blue-600"
                        />
                    </div>
                    <div className="flex items-center gap-3">
                        <label className="text-sm font-medium text-slate-700 w-24">Min Samples: {minSamples}</label>
                        <input 
                            type="range" min="2" max="20" step="1" 
                            value={minSamples} onChange={(e) => setMinSamples(parseInt(e.target.value))}
                            className="w-24 accent-blue-600"
                        />
                    </div>
                </div>
            </ParameterControl>

            {!data && loading ? <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div> : renderContent()}

            <InsightsPanel 
                title="DBSCAN (Density-Based Spatial Clustering)"
                description="Groups together closely packed points based on density. Points lying alone in low-density regions are marked as outliers (noise)."
                whenToUse="When you want to discover clusters of arbitrary shapes and automatically identify anomalies or noise."
                advantages="Does not require specifying the number of clusters (K), robust to outliers, and can find non-linear shapes."
                limitations="Struggles with clusters of varying density, highly sensitive to epsilon and min_samples parameters."
            />
        </div>
    );
};
