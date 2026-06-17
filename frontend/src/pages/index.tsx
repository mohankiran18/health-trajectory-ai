import React, { useState } from 'react';
import Head from 'next/head';
import DashboardLayout from '../components/DashboardLayout';
import { ModelSelector, ModelType } from '../components/explore/ModelSelector';
import { KMeansView } from '../components/explore/KMeansView';
import { GMMView } from '../components/explore/GMMView';
import { DBSCANView } from '../components/explore/DBSCANView';
import { HierarchicalView } from '../components/explore/HierarchicalView';
import { RLView } from '../components/explore/RLView';
import { ComparisonView } from '../components/explore/ComparisonView';
import { Cpu } from 'lucide-react';

export default function ExploreDashboardPage() {
    const [selectedModel, setSelectedModel] = useState<ModelType>('compare');

    const renderModelView = () => {
        switch (selectedModel) {
            case 'kmeans': return <KMeansView />;
            case 'gmm': return <GMMView />;
            case 'dbscan': return <DBSCANView />;
            case 'hierarchical': return <HierarchicalView />;
            case 'rl': return <RLView />;
            case 'compare': return <ComparisonView />;
            default: return null;
        }
    };

    return (
        <>
            <Head>
                <title>ML Model Exploration | HealthTraj AI</title>
            </Head>

            {/* Background elements */}
            <div className="bg-slate-50 min-h-screen fixed inset-0 -z-10" />
            <div className="fixed inset-0 -z-10 bg-[radial-gradient(#e5e7eb_1px,transparent_1px)] [background-size:16px_16px] opacity-40" />

            <DashboardLayout>
                <div className="max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                    
                    <div className="mb-10">
                        <div className="flex items-center gap-2 mb-2 text-blue-600 font-semibold tracking-wide uppercase text-sm">
                            <Cpu size={18} />
                            <span>Interactive Analysis</span>
                        </div>
                        <h1 className="text-4xl md:text-5xl font-extrabold text-slate-900 tracking-tight mb-4">
                            ML Model Exploration Dashboard
                        </h1>
                        <p className="text-lg text-slate-600 max-w-3xl">
                            Compare different unsupervised learning architectures and policies applied to health trajectory data. Adjust hyperparameters to instantly see their unique perspectives and mathematical interpretations.
                        </p>
                    </div>

                    <ModelSelector selected={selectedModel} onSelect={setSelectedModel} />
                    
                    <div className="min-h-[600px]">
                        {renderModelView()}
                    </div>
                </div>
            </DashboardLayout>
        </>
    );
}
