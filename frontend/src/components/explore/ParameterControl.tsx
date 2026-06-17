import React from 'react';
import { Settings2 } from 'lucide-react';

interface ParameterControlProps {
    title: string;
    description?: string;
    children: React.ReactNode;
}

export const ParameterControl: React.FC<ParameterControlProps> = ({ title, description, children }) => {
    return (
        <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200 mb-6 flex flex-col md:flex-row md:items-center justify-between gap-4 animate-in fade-in">
            <div>
                <div className="flex items-center gap-2 font-semibold text-slate-800 mb-1">
                    <Settings2 className="w-4 h-4 text-slate-500" />
                    {title}
                </div>
                {description && <p className="text-sm text-slate-500">{description}</p>}
            </div>
            <div className="flex items-center gap-4">
                {children}
            </div>
        </div>
    );
};
