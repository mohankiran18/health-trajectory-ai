import React, { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { exploreApi } from '../../utils/exploreApi';
import { MetricsPanel, MetricItem, MetricQuality } from './MetricsPanel';
import { InsightsPanel } from './InsightsPanel';
import { ParameterControl } from './ParameterControl';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

export const GMMView: React.FC = () => {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [components, setComponents] = useState(3);
    const [debouncedComponents, setDebouncedComponents] = useState(3);

    useEffect(() => {
        const timer = setTimeout(() => setDebouncedComponents(components), 500);
        return () => clearTimeout(timer);
    }, [components]);

    useEffect(() => {
        setLoading(true);
        exploreApi.getGMM(debouncedComponents).then((res) => {
            setData(res);
            setLoading(false);
        }).catch(console.error);
    }, [debouncedComponents]);

    const renderContent = () => {
        if (!data) return null;

        const bic = data.metrics.bic;
        const bicQuality: MetricQuality = bic < 500 ? 'good' : (bic < 1500 ? 'moderate' : 'poor');

        const metrics: MetricItem[] = [
            { 
                label: 'Components', 
                value: components,
                tooltip: 'Number of Gaussian distributions in the mixture.' 
            },
            { 
                label: 'Log Likelihood', 
                value: data.metrics.log_likelihood?.toLocaleString(undefined, {maximumFractionDigits:0}) || 'N/A',
                tooltip: 'Measures how likely the model generated the observed data. Higher (less negative) is better.' 
            },
            { 
                label: 'AIC', 
                value: data.metrics.aic?.toLocaleString(undefined, {maximumFractionDigits:0}) || 'N/A',
                tooltip: 'Akaike Information Criterion. Estimates relative quality of statistical models. Lower is better.' 
            },
            { 
                label: 'BIC', 
                value: bic?.toLocaleString(undefined, {maximumFractionDigits:0}) || 'N/A',
                quality: bicQuality,
                tooltip: 'Bayesian Information Criterion. Penalizes model complexity more heavily than AIC. Lower is better.' 
            },
        ];

        return (
            <div className={`space-y-6 transition-opacity duration-300 ${loading ? 'opacity-50' : 'opacity-100'}`}>
                <MetricsPanel metrics={metrics} />
                
                <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
                    <Plot
                        data={[
                            {
                                z: data.contours.z,
                                x: data.contours.x,
                                y: data.contours.y,
                                type: 'contour',
                                colorscale: 'Blues',
                                showscale: false,
                                opacity: 0.5,
                                contours: { showlines: false },
                                name: 'Probability Contours'
                            },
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
                                    line: { color: 'white', width: 0.5 }
                                }
                            }
                        ]}
                        layout={{ 
                            title: { text: `GMM Probability Contours (n=${debouncedComponents})` },
                            autosize: true, 
                            margin: { t: 40, b: 30, l: 30, r: 10 },
                            paper_bgcolor: 'rgba(0,0,0,0)',
                            plot_bgcolor: 'rgba(0,0,0,0)'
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
            <ParameterControl title="Hyperparameters" description="Adjust number of components to see contour changes.">
                <div className="flex items-center gap-3">
                    <label className="text-sm font-medium text-slate-700">Components: {components}</label>
                    <input 
                        type="range" 
                        min="2" 
                        max="8" 
                        step="1" 
                        value={components} 
                        onChange={(e) => setComponents(parseInt(e.target.value))}
                        className="w-32 accent-blue-600"
                    />
                </div>
            </ParameterControl>

            {!data && loading ? <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div> : renderContent()}

            <InsightsPanel 
                title="Gaussian Mixture Model (GMM)"
                description="Models the data as a mixture of multiple Gaussian distributions. Performs soft clustering, assigning a probability of belonging to each cluster (visualized as contours)."
                whenToUse="When clusters have elliptical shapes, different sizes, or overlapping boundaries. Also useful when you need to know the confidence/probability of an assignment."
                advantages="Highly flexible (can model ellipses, not just spheres), accounts for cluster covariance, and provides soft assignments."
                limitations="Harder to interpret than K-Means, prone to overfitting with many dimensions, and slower to train on large datasets."
            />
        </div>
    );
};
