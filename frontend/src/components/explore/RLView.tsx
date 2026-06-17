import React, { useEffect, useState } from 'react';
import dynamic from 'next/dynamic';
import { exploreApi } from '../../utils/exploreApi';
import { MetricsPanel, MetricItem, MetricQuality } from './MetricsPanel';
import { InsightsPanel } from './InsightsPanel';
import { ParameterControl } from './ParameterControl';

const Plot = dynamic(() => import('react-plotly.js'), { ssr: false });

export const RLView: React.FC = () => {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(true);
    const [episodes, setEpisodes] = useState(220);
    const [debouncedEpisodes, setDebouncedEpisodes] = useState(220);

    useEffect(() => {
        const timer = setTimeout(() => setDebouncedEpisodes(episodes), 500);
        return () => clearTimeout(timer);
    }, [episodes]);

    useEffect(() => {
        setLoading(true);
        exploreApi.getRL(debouncedEpisodes).then((res) => {
            setData(res);
            setLoading(false);
        }).catch(console.error);
    }, [debouncedEpisodes]);

    const renderContent = () => {
        if (!data) return null;

        const epsList = data.progress.episode;
        const rewards = data.progress.reward;
        const rollingRewards = data.progress.rolling_reward;

        const finalReward = rollingRewards[rollingRewards.length - 1];
        const initialReward = rollingRewards[0];
        // handle division by zero or near zero
        const denom = Math.abs(initialReward) < 0.01 ? 0.01 : Math.abs(initialReward);
        const improvement = (((finalReward - initialReward) / denom) * 100);
        
        let impQuality: MetricQuality = 'moderate';
        if (improvement > 20) impQuality = 'good';
        else if (improvement < 0) impQuality = 'poor';

        const metrics: MetricItem[] = [
            { 
                label: 'Episodes Trained', 
                value: epsList.length,
                tooltip: 'Number of training iterations completed.'
            },
            { 
                label: 'Final Rolling Reward', 
                value: finalReward.toFixed(2),
                tooltip: 'Average reward over the last 24 episodes.'
            },
            { 
                label: 'Policy Improvement', 
                value: `${improvement >= 0 ? '+' : ''}${improvement.toFixed(1)}%`, 
                description: 'vs initial performance',
                quality: impQuality,
                tooltip: 'Percentage improvement of the final rolling reward compared to the initial rolling reward.'
            },
        ];

        return (
            <div className={`space-y-6 transition-opacity duration-300 ${loading ? 'opacity-50' : 'opacity-100'}`}>
                <MetricsPanel metrics={metrics} />
                
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
                        <Plot
                            data={[
                                {
                                    x: epsList,
                                    y: rewards,
                                    mode: 'lines',
                                    type: 'scatter',
                                    name: 'Episode Reward',
                                    line: { color: '#cbd5e1', width: 1 }
                                },
                                {
                                    x: epsList,
                                    y: rollingRewards,
                                    mode: 'lines',
                                    type: 'scatter',
                                    name: 'Rolling Avg (24)',
                                    line: { color: '#8b5cf6', width: 3 }
                                }
                            ]}
                            layout={{ 
                                title: { text: `Agent Learning Progress (Eps=${debouncedEpisodes})` },
                                autosize: true, 
                                margin: { t: 40, b: 40, l: 40, r: 10 },
                                xaxis: { title: { text: 'Episode' } },
                                yaxis: { title: { text: 'Cumulative Reward' } },
                                paper_bgcolor: 'rgba(0,0,0,0)',
                                plot_bgcolor: 'rgba(0,0,0,0)',
                                legend: { orientation: 'h', y: -0.2 }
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
                                    z: data.q_table,
                                    x: ['Rest', 'Light', 'Intense'],
                                    y: ['Fatigued', 'Normal', 'Energized'],
                                    type: 'heatmap',
                                    colorscale: 'Magma',
                                    hoverongaps: false
                                }
                            ]}
                            layout={{ 
                                title: { text: 'Learned Policy (Final Q-Table)' },
                                autosize: true,
                                margin: { t: 40, b: 40, l: 70, r: 20 },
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
            <ParameterControl title="Training Setup" description="Adjust number of episodes to see how the policy evolves.">
                <div className="flex items-center gap-3">
                    <label className="text-sm font-medium text-slate-700 w-24">Episodes: {episodes}</label>
                    <input 
                        type="range" min="10" max="1000" step="10" 
                        value={episodes} onChange={(e) => setEpisodes(parseInt(e.target.value))}
                        className="w-32 accent-blue-600"
                    />
                </div>
            </ParameterControl>

            {!data && loading ? <div className="animate-pulse h-96 bg-slate-100 rounded-xl"></div> : renderContent()}

            <InsightsPanel 
                title="Q-Learning (Reinforcement Learning)"
                description="The simulated agent learns an optimal policy (action selection) by interacting with an environment to maximize cumulative reward. The Q-Table shows the expected utility of taking a given action in a given state."
                whenToUse="For sequential decision making tasks where actions influence future states (e.g., optimizing health habits over a week given changing energy states)."
                advantages="Adapts to delayed consequences, finds non-obvious long-term strategies, and doesn't require a pre-labeled dataset."
                limitations="Environment must be fully definable (states/actions/rewards), can be slow to converge, and struggles with continuous state/action spaces without Deep RL."
            />
        </div>
    );
};
