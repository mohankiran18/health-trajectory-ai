import React, { useEffect, useState } from 'react';
import Head from 'next/head';
import DashboardLayout from '../components/DashboardLayout';
import { exploreApi } from '../utils/exploreApi';
import { BookOpen, Database, BarChart2, AlertTriangle, ShieldCheck, Activity, Target } from 'lucide-react';
import dynamic from 'next/dynamic';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

export default function InsightsPage() {
    const [insights, setInsights] = useState<any>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        exploreApi.getInsights()
            .then(res => {
                setInsights(res);
                setLoading(false);
            })
            .catch(console.error);
    }, []);

    if (loading || !insights) {
        return (
            <DashboardLayout>
                <div className="max-w-[1400px] mx-auto px-4 py-8">
                    <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div>
                </div>
            </DashboardLayout>
        );
    }

    return (
        <>
            <Head>
                <title>Cluster Analysis & Insights | HealthTraj AI</title>
            </Head>

            {/* Background elements */}
            <div className="bg-slate-50 min-h-screen fixed inset-0 -z-10" />
            <div className="fixed inset-0 -z-10 bg-[radial-gradient(#e5e7eb_1px,transparent_1px)] [background-size:16px_16px] opacity-40" />

            <DashboardLayout>
                <div className="max-w-[1400px] mx-auto px-4 sm:px-6 lg:px-8 py-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                    
                    <div className="mb-10">
                        <div className="flex items-center gap-2 mb-2 text-blue-600 font-semibold tracking-wide uppercase text-sm">
                            <BookOpen size={18} />
                            <span>Academic Validation</span>
                        </div>
                        <h1 className="text-4xl md:text-5xl font-extrabold text-slate-900 tracking-tight mb-4">
                            Cluster Analysis & Insights
                        </h1>
                        <p className="text-lg text-slate-600 max-w-3xl">
                            A comprehensive validation of the unsupervised learning pipelines. This page explicitly details the dataset properties, how models interpret the feature space, and the data-driven reasoning behind cluster labeling.
                        </p>
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
                        {/* A. Dataset Overview */}
                        <div className="bg-white rounded-xl p-6 shadow-sm border border-slate-200">
                            <div className="flex items-center gap-3 mb-4 text-slate-800 border-b border-slate-100 pb-3">
                                <Database className="w-5 h-5 text-blue-600" />
                                <h2 className="font-semibold text-lg">A. Dataset Overview</h2>
                            </div>
                            <div className="space-y-4">
                                <div className="flex justify-between">
                                    <span className="text-slate-500">Total Samples</span>
                                    <span className="font-bold text-slate-900">{insights.dataset.samples.toLocaleString()}</span>
                                </div>
                                <div className="flex justify-between">
                                    <span className="text-slate-500">Feature Dimensions</span>
                                    <span className="font-bold text-slate-900">{insights.dataset.features}</span>
                                </div>
                                <div>
                                    <span className="text-slate-500 block mb-2">Preprocessing Pipeline:</span>
                                    <ul className="list-disc pl-5 text-sm text-slate-700 space-y-1">
                                        {insights.dataset.preprocessing.map((step: string, i: number) => (
                                            <li key={i}>{step}</li>
                                        ))}
                                    </ul>
                                </div>
                            </div>
                        </div>

                        {/* F. Fault Tolerance */}
                        <div className="bg-white rounded-xl p-6 shadow-sm border border-slate-200 lg:col-span-2">
                            <div className="flex items-center gap-3 mb-4 text-slate-800 border-b border-slate-100 pb-3">
                                <ShieldCheck className="w-5 h-5 text-emerald-600" />
                                <h2 className="font-semibold text-lg">F. Fault Tolerance & Anomaly Handling</h2>
                            </div>
                            <div className="grid sm:grid-cols-2 gap-6">
                                <div>
                                    <h3 className="font-medium text-slate-800 mb-2 flex items-center gap-2">
                                        <AlertTriangle className="w-4 h-4 text-amber-500" /> Outlier Detection
                                    </h3>
                                    <p className="text-sm text-slate-600 leading-relaxed mb-3">
                                        Using an Isolation Forest, the system identified <strong>{insights.anomalies.total_anomalies} anomalies</strong> ({ (insights.anomalies.anomaly_rate * 100).toFixed(1) }% contamination). 
                                        Unlike K-Means which forces all points into clusters, DBSCAN natively isolates these noise points (labeled as -1).
                                    </p>
                                </div>
                                <div>
                                    <h3 className="font-medium text-slate-800 mb-2">Missing Data Handling</h3>
                                    <p className="text-sm text-slate-600 leading-relaxed">
                                        The pipeline utilizes strict Median Imputation for missing features to prevent skewing the PCA projection. Dynamic user data is reprocessed through the `StandardScaler` ensuring new entries align with the established distribution space.
                                    </p>
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* D. Data-Driven Interpretation */}
                    <div className="bg-white rounded-xl p-6 shadow-sm border border-slate-200 mb-8">
                        <div className="flex items-center gap-3 mb-4 text-slate-800 border-b border-slate-100 pb-3">
                            <Target className="w-5 h-5 text-indigo-600" />
                            <h2 className="font-semibold text-lg">D. Cluster Interpretation (Data-Driven Mapping)</h2>
                        </div>
                        <div className="mb-6 bg-slate-50 p-4 rounded-lg border border-slate-200">
                            <h4 className="font-semibold text-sm text-slate-800 mb-2">Transparency Note: How these labels are generated</h4>
                            <p className="text-sm text-slate-600">
                                Cluster profiles are computed by extracting the centroid mean for all features. These means are compared against the global dataset mean.
                                A relative percentage deviation is calculated. Labels are dynamically assigned based only on features that deviate significantly (&gt;15%) from the norm.
                            </p>
                        </div>
                        
                        <div className="grid md:grid-cols-3 gap-6">
                            {insights.interpretations.map((cluster: any, idx: number) => (
                                <div key={idx} className="border border-slate-200 rounded-lg p-5 hover:shadow-md transition-shadow">
                                    <div className="flex justify-between items-start mb-3">
                                        <span className="bg-indigo-100 text-indigo-800 text-xs font-bold px-2 py-1 rounded uppercase tracking-wider">
                                            Cluster {cluster.cluster_id}
                                        </span>
                                        <span className="text-sm font-medium text-slate-500">{cluster.percentage}% of data</span>
                                    </div>
                                    <h3 className="text-lg font-bold text-slate-900 mb-4">{cluster.label}</h3>
                                    
                                    <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Defining Deviations</h4>
                                    <ul className="space-y-2 mb-4">
                                        {cluster.key_features.map((feat: any, fIdx: number) => (
                                            <li key={fIdx} className="text-sm flex items-center gap-2">
                                                <span className={`w-2 h-2 rounded-full ${feat.direction === 'High' ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                                                <span className="font-medium text-slate-700">{feat.feature}:</span>
                                                <span className={feat.direction === 'High' ? 'text-emerald-600 font-medium' : 'text-rose-600 font-medium'}>
                                                    {feat.direction === 'High' ? '+' : ''}{feat.pct_diff.toFixed(1)}%
                                                </span>
                                            </li>
                                        ))}
                                    </ul>
                                    <p className="text-sm text-slate-600 italic">
                                        Interpretation: Represents individuals with distinctly {cluster.key_features[0]?.direction.toLowerCase()} {cluster.key_features[0]?.feature} compared to the average population.
                                    </p>
                                </div>
                            ))}
                        </div>
                    </div>

                    {/* E. Model Comparison Summary */}
                    <div className="bg-white rounded-xl p-6 shadow-sm border border-slate-200 mb-8">
                        <div className="flex items-center gap-3 mb-4 text-slate-800 border-b border-slate-100 pb-3">
                            <BarChart2 className="w-5 h-5 text-purple-600" />
                            <h2 className="font-semibold text-lg">E. Model Comparison Summary</h2>
                        </div>
                        <div className="grid md:grid-cols-3 gap-6">
                            <div className="p-4 bg-slate-50 rounded-lg">
                                <h3 className="font-bold text-slate-800 mb-2">K-Means</h3>
                                <p className="text-sm text-slate-600">
                                    <strong>Why use it:</strong> Provides the cleanest segmentation and highest Silhouette scores for spherical distributions.
                                    <br/><br/>
                                    <strong>Drawback:</strong> Highly sensitive to outliers. It forces all noise points into the nearest cluster, skewing the centroids.
                                </p>
                            </div>
                            <div className="p-4 bg-slate-50 rounded-lg">
                                <h3 className="font-bold text-slate-800 mb-2">DBSCAN</h3>
                                <p className="text-sm text-slate-600">
                                    <strong>Why use it:</strong> Superior at handling noise. It explicitly identifies sparse, low-density regions as outliers, protecting the core clusters.
                                    <br/><br/>
                                    <strong>Drawback:</strong> Struggles with varying density, resulting in many points being dropped if `eps` is not tuned perfectly.
                                </p>
                            </div>
                            <div className="p-4 bg-slate-50 rounded-lg">
                                <h3 className="font-bold text-slate-800 mb-2">Gaussian Mixture (GMM)</h3>
                                <p className="text-sm text-slate-600">
                                    <strong>Why use it:</strong> Best for overlapping distributions. Provides soft-clustering probabilities, modeling elliptical variance instead of rigid boundaries.
                                    <br/><br/>
                                    <strong>Drawback:</strong> Computationally heavier and prone to overfitting on low-variance features.
                                </p>
                            </div>
                        </div>
                    </div>

                    {/* G. RL */}
                    <div className="bg-white rounded-xl p-6 shadow-sm border border-slate-200">
                        <div className="flex items-center gap-3 mb-4 text-slate-800 border-b border-slate-100 pb-3">
                            <Activity className="w-5 h-5 text-rose-600" />
                            <h2 className="font-semibold text-lg">G. Reinforcement Learning Integration</h2>
                        </div>
                        <div className="text-sm text-slate-600 leading-relaxed max-w-4xl space-y-4">
                            <p>
                                The Reinforcement Learning (Q-Learning) module acts as a policy optimizer on top of the clustered states. 
                            </p>
                            <p>
                                <strong>Optimization Target:</strong> The agent learns an optimal behavior policy (e.g., choosing between Rest, Light Activity, Intense Activity) given a current health state (e.g., Fatigued, Normal, Energized).
                            </p>
                            <p>
                                <strong>Reward Function:</strong> The reward is derived from the statistical transition probability matrix. Actions that transition the user from a high-risk cluster to a healthier cluster yield positive rewards, while actions leading to sedentary or risky clusters yield negative rewards.
                            </p>
                            <p>
                                <strong>Impact:</strong> Over iterations, the Q-table converges, providing actionable, personalized recommendations that maximize long-term health trajectory improvement.
                            </p>
                        </div>
                    </div>

                </div>
            </DashboardLayout>
        </>
    );
}
