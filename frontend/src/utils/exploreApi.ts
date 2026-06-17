import axios from 'axios';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export const exploreApi = {
    getKMeans: async (nClusters: number = 3) => {
        const response = await axios.get(`${API_BASE_URL}/api/explore/kmeans`, { params: { n_clusters: nClusters } });
        return response.data;
    },
    getGMM: async (nComponents: number = 3) => {
        const response = await axios.get(`${API_BASE_URL}/api/explore/gmm`, { params: { n_components: nComponents } });
        return response.data;
    },
    getDBSCAN: async (eps: number = 1.45, minSamples: number = 6) => {
        const response = await axios.get(`${API_BASE_URL}/api/explore/dbscan`, { params: { eps, min_samples: minSamples } });
        return response.data;
    },
    getHierarchical: async (linkageMethod: string = 'ward', nClusters: number = 3) => {
        const response = await axios.get(`${API_BASE_URL}/api/explore/hierarchical`, { params: { linkage_method: linkageMethod, n_clusters: nClusters } });
        return response.data;
    },
    getRL: async (episodes: number = 220) => {
        const response = await axios.get(`${API_BASE_URL}/api/explore/rl`, { params: { episodes } });
        return response.data;
    },
    getInsights: async () => {
        const response = await axios.get(`${API_BASE_URL}/api/explore/insights`);
        return response.data;
    }
};
