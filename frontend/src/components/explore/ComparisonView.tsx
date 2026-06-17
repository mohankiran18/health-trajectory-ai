import React, { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { exploreApi } from '../../utils/exploreApi';
import { Check, Columns } from 'lucide-react';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

type CompareModelType = 'kmeans' | 'gmm' | 'dbscan' | 'hierarchical';

interface ModelData {
    id: CompareModelType;
    label: string;
    data: any;
}

export const ComparisonView: React.FC = () => {
    const [selectedModels, setSelectedModels] = useState<CompareModelType[]>(['kmeans', 'gmm', 'dbscan']);
    const [modelData, setModelData] = useState<Record<string, any>>({});
    const [loading, setLoading] = useState(true);

    const availableModels: { id: CompareModelType; label: string }[] = [
        { id: 'kmeans', label: 'K-Means (K=3)' },
        { id: 'gmm', label: 'GMM (n=3)' },
        { id: 'dbscan', label: 'DBSCAN (eps=1.45)' },
        { id: 'hierarchical', label: 'Hierarchical (Ward, K=3)' }
    ];

    useEffect(() => {
        const fetchAll = async () => {
            setLoading(true);
            try {
                const [kmeans, gmm, dbscan, hierarchical] = await Promise.all([
                    exploreApi.getKMeans(3),
                    exploreApi.getGMM(3),
                    exploreApi.getDBSCAN(1.45, 6),
                    exploreApi.getHierarchical('ward', 3)
                ]);

                setModelData({
                    kmeans,
                    gmm,
                    dbscan,
                    hierarchical
                });
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        };

        if (Object.keys(modelData).length === 0) {
            fetchAll();
        }
    }, [modelData]);

    const toggleModel = (id: CompareModelType) => {
        if (selectedModels.includes(id)) {
            if (selectedModels.length > 1) {
                setSelectedModels(selectedModels.filter(m => m !== id));
            }
        } else {
            if (selectedModels.length < 4) {
                setSelectedModels([...selectedModels, id]);
            }
        }
    };

    if (loading || Object.keys(modelData).length === 0) {
        return <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div>;
    }

    // Prepare scatter plots
    const renderScatter = (id: CompareModelType) => {
        const data = modelData[id];
        if (!data) return null;

        let traces: any[] = [];
        
        if (id === 'dbscan') {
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
            traces = [
                { x: coreX, y: coreY, mode: 'markers', type: 'scatter', marker: { color: coreC, colorscale: 'Viridis', size: 6 } },
                { x: noiseX, y: noiseY, mode: 'markers', type: 'scatter', marker: { color: '#94a3b8', size: 4, symbol: 'x' } }
            ];
        } else {
            traces = [{
                x: data.scatter.x,
                y: data.scatter.y,
                mode: 'markers',
                type: 'scatter',
                marker: { color: data.scatter.cluster, colorscale: id === 'kmeans' ? 'Viridis' : 'Portland', size: 6 }
            }];
        }

        const label = availableModels.find(m => m.id === id)?.label;

        return (
            <div key={id} className="bg-white p-2 rounded-xl shadow-sm border border-slate-200">
                <Plot
                    data={traces}
                    layout={{ 
                        title: { text: label, font: { size: 14 } }, 
                        autosize: true, 
                        margin: { t: 30, b: 20, l: 20, r: 10 },
                        showlegend: false,
                        xaxis: { showticklabels: false },
                        yaxis: { showticklabels: false }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '300px' }}
                    config={{ responsive: true, displayModeBar: false }}
                />
            </div>
        );
    };

    return (
        <div className="animate-in fade-in duration-500 space-y-6">
            <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div className="flex items-center gap-2 font-semibold text-slate-800">
                    <Columns className="w-5 h-5 text-blue-600" />
                    Select Models to Compare (Max 4)
                </div>
                <div className="flex flex-wrap gap-2">
                    {availableModels.map(model => {
                        const isSelected = selectedModels.includes(model.id);
                        return (
                            <button
                                key={model.id}
                                onClick={() => toggleModel(model.id)}
                                className={`px-3 py-1.5 text-sm font-medium rounded-md transition-colors flex items-center gap-1.5 border
                                    ${isSelected 
                                        ? 'bg-blue-50 text-blue-700 border-blue-200' 
                                        : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
                                    }`}
                            >
                                <div className={`w-4 h-4 rounded-full border flex items-center justify-center ${isSelected ? 'bg-blue-600 border-blue-600' : 'border-slate-300'}`}>
                                    {isSelected && <Check className="w-3 h-3 text-white" />}
                                </div>
                                {model.label}
                            </button>
                        );
                    })}
                </div>
            </div>

            <div className={`grid gap-4 ${selectedModels.length === 2 ? 'grid-cols-2' : selectedModels.length === 3 ? 'grid-cols-3' : 'grid-cols-2 lg:grid-cols-4'}`}>
                {selectedModels.map(id => renderScatter(id))}
            </div>

            <div className="bg-white rounded-xl shadow-sm border border-slate-200 overflow-hidden">
                <div className="px-6 py-4 border-b border-slate-200 bg-slate-50">
                    <h3 className="font-semibold text-slate-800">Metrics Comparison</h3>
                </div>
                <div className="overflow-x-auto">
                    <table className="w-full text-sm text-left">
                        <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                            <tr>
                                <th className="px-6 py-3 font-semibold">Metric</th>
                                {selectedModels.map(id => (
                                    <th key={id} className="px-6 py-3 font-semibold">{availableModels.find(m => m.id === id)?.label}</th>
                                ))}
                            </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                            <tr>
                                <td className="px-6 py-4 font-medium text-slate-800">Silhouette Score</td>
                                {selectedModels.map(id => {
                                    const val = modelData[id]?.metrics?.silhouette;
                                    const best = id === 'kmeans' ? true : false; // simplistic highlight
                                    return (
                                        <td key={id} className="px-6 py-4">
                                            {val !== undefined && val !== null ? (
                                                <span className={val > 0.4 ? 'text-emerald-600 font-bold' : ''}>{val.toFixed(3)}</span>
                                            ) : '-'}
                                        </td>
                                    );
                                })}
                            </tr>
                            <tr>
                                <td className="px-6 py-4 font-medium text-slate-800">Davies-Bouldin</td>
                                {selectedModels.map(id => {
                                    const val = modelData[id]?.metrics?.davies_bouldin;
                                    return (
                                        <td key={id} className="px-6 py-4">
                                            {val !== undefined && val !== null ? (
                                                <span className={val < 0.8 ? 'text-emerald-600 font-bold' : ''}>{val.toFixed(3)}</span>
                                            ) : '-'}
                                        </td>
                                    );
                                })}
                            </tr>
                            <tr>
                                <td className="px-6 py-4 font-medium text-slate-800">Clusters Found</td>
                                {selectedModels.map(id => {
                                    let val = modelData[id]?.metrics?.clusters;
                                    if (id === 'kmeans') val = 3;
                                    if (id === 'gmm') val = 3;
                                    if (id === 'hierarchical') val = 3;
                                    return <td key={id} className="px-6 py-4">{val || '-'}</td>;
                                })}
                            </tr>
                            <tr>
                                <td className="px-6 py-4 font-medium text-slate-800">Noise Points</td>
                                {selectedModels.map(id => {
                                    const val = modelData[id]?.metrics?.noise_points;
                                    return <td key={id} className="px-6 py-4">{val !== undefined ? val : '0'}</td>;
                                })}
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
};
