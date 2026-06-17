import React from 'react';
import { Target, Layers, ScatterChart, Network, Activity, SplitSquareHorizontal } from 'lucide-react';

export type ModelType = 'kmeans' | 'gmm' | 'dbscan' | 'hierarchical' | 'rl' | 'compare';

interface ModelSelectorProps {
    selected: ModelType;
    onSelect: (model: ModelType) => void;
}

export const ModelSelector: React.FC<ModelSelectorProps> = ({ selected, onSelect }) => {
    const models: { id: ModelType; label: string; icon: React.ReactNode }[] = [
        { id: 'kmeans', label: 'K-Means & Elbow', icon: <Target className="w-5 h-5" /> },
        { id: 'gmm', label: 'Gaussian Mixture', icon: <Layers className="w-5 h-5" /> },
        { id: 'dbscan', label: 'DBSCAN', icon: <ScatterChart className="w-5 h-5" /> },
        { id: 'hierarchical', label: 'Hierarchical', icon: <Network className="w-5 h-5" /> },
        { id: 'rl', label: 'Reinforcement Learning', icon: <Activity className="w-5 h-5" /> },
        { id: 'compare', label: 'Compare Models', icon: <SplitSquareHorizontal className="w-5 h-5" /> }
    ];

    return (
        <div className="flex flex-wrap gap-2 mb-8 bg-white p-2 rounded-xl shadow-sm border border-slate-200">
            {models.map((model) => (
                <button
                    key={model.id}
                    onClick={() => onSelect(model.id)}
                    className={`flex-1 min-w-[150px] px-4 py-3 text-sm font-semibold rounded-lg transition-all duration-200 flex items-center justify-center gap-2
                        ${selected === model.id 
                            ? 'bg-blue-600 text-white shadow-md transform scale-[1.02]' 
                            : 'bg-transparent text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                        }`}
                >
                    {model.icon}
                    {model.label}
                </button>
            ))}
        </div>
    );
};
