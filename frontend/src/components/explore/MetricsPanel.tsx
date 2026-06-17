import React, { useState } from 'react';
import { HelpCircle } from 'lucide-react';

export type MetricQuality = 'good' | 'moderate' | 'poor' | 'neutral';

export interface MetricItem {
    label: string;
    value: string | number;
    description?: string;
    quality?: MetricQuality;
    tooltip?: string;
}

interface MetricsPanelProps {
    metrics: MetricItem[];
}

const QualityBadge: React.FC<{ quality: MetricQuality }> = ({ quality }) => {
    if (quality === 'neutral') return null;
    
    const styles = {
        good: 'bg-emerald-100 text-emerald-700 border-emerald-200',
        moderate: 'bg-amber-100 text-amber-700 border-amber-200',
        poor: 'bg-rose-100 text-rose-700 border-rose-200'
    };

    const labels = {
        good: 'Good',
        moderate: 'Moderate',
        poor: 'Poor'
    };

    return (
        <span className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full border ${styles[quality]}`}>
            {labels[quality]}
        </span>
    );
};

export const MetricsPanel: React.FC<MetricsPanelProps> = ({ metrics }) => {
    return (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-6">
            {metrics.map((m, i) => (
                <div key={i} className="bg-white rounded-xl p-6 shadow-sm border border-slate-200 transition-all hover:shadow-md relative group">
                    <div className="flex justify-between items-start mb-2">
                        <div className="flex items-center gap-1.5">
                            <p className="text-sm font-semibold text-slate-500 uppercase tracking-wider">{m.label}</p>
                            {m.tooltip && (
                                <div className="relative flex items-center">
                                    <HelpCircle className="w-4 h-4 text-slate-400 cursor-help" />
                                    <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 w-48 p-2 bg-slate-800 text-white text-xs rounded-md opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-10 text-center">
                                        {m.tooltip}
                                        <div className="absolute top-full left-1/2 -translate-x-1/2 border-4 border-transparent border-t-slate-800"></div>
                                    </div>
                                </div>
                            )}
                        </div>
                        {m.quality && <QualityBadge quality={m.quality} />}
                    </div>
                    
                    <p className="text-3xl font-bold text-slate-900">{m.value}</p>
                    {m.description && <p className="text-sm text-slate-500 mt-2">{m.description}</p>}
                </div>
            ))}
        </div>
    );
};
