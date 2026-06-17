import React from 'react';
import { Lightbulb, Target, AlertTriangle } from 'lucide-react';

interface InsightsPanelProps {
    title: string;
    description: string;
    whenToUse: string;
    advantages: string;
    limitations: string;
}

export const InsightsPanel: React.FC<InsightsPanelProps> = ({ title, description, whenToUse, advantages, limitations }) => {
    return (
        <div className="bg-gradient-to-br from-emerald-50 to-white rounded-xl p-6 shadow-sm border border-emerald-100 mt-6">
            <div className="flex items-center gap-2 mb-4">
                <Lightbulb className="w-6 h-6 text-emerald-600" />
                <h3 className="text-xl font-bold text-emerald-900">{title}</h3>
            </div>
            
            <p className="text-slate-700 mb-6 leading-relaxed">
                <strong className="text-slate-900">What it does:</strong> {description}
            </p>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="bg-white/60 p-4 rounded-lg border border-emerald-50">
                    <div className="flex items-center gap-2 mb-2 text-blue-700 font-semibold">
                        <Target className="w-4 h-4" /> When to use
                    </div>
                    <p className="text-sm text-slate-600">{whenToUse}</p>
                </div>
                
                <div className="bg-white/60 p-4 rounded-lg border border-emerald-50">
                    <div className="flex items-center gap-2 mb-2 text-emerald-700 font-semibold">
                        <span className="text-lg leading-none">+</span> Advantages
                    </div>
                    <p className="text-sm text-slate-600">{advantages}</p>
                </div>

                <div className="bg-white/60 p-4 rounded-lg border border-emerald-50">
                    <div className="flex items-center gap-2 mb-2 text-rose-700 font-semibold">
                        <AlertTriangle className="w-4 h-4" /> Limitations
                    </div>
                    <p className="text-sm text-slate-600">{limitations}</p>
                </div>
            </div>
        </div>
    );
};
