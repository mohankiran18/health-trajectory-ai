# Health Trajectory AI: Complete Project Explanation

This document provides a comprehensive, structured explanation of the Health Trajectory AI project. It is designed to help you prepare for vivas, interviews, and presentations by detailing the architecture, ML techniques, data pipeline, and business insights.

---

## 1. PROJECT OVERVIEW

* **What the project does:** The project is an end-to-end Unsupervised Machine Learning system that analyzes wearable health data (like steps, sleep, and heart rate) to discover underlying behavioral patterns, group users into distinct lifestyle profiles, and flag abnormal health days.
* **Problem Statement:** Wearables generate massive volumes of raw data, but users and healthcare providers struggle to interpret it. Looking at raw numbers (e.g., 8,000 steps, 6 hours sleep) doesn't automatically reveal if a user is maintaining a healthy lifestyle or experiencing a hidden health decline.
* **Objective & Motivation:** To automatically extract actionable insights from unstructured health data without needing human-labeled examples. By clustering users and detecting anomalies, the system enables proactive health management.
* **Real-world Use Case:** 
  * **Health Insurance:** Segmenting policyholders to offer personalized premium discounts for consistently healthy behaviors.
  * **Digital Health Apps:** Providing personalized coaching (e.g., alerting a user: "Your resting heart rate is unusually high today given your low activity").

---

## 2. DATA UNDERSTANDING

* **Data Type:** Multivariate tabular time-series data (daily aggregations of wearable sensor metrics).
* **Key Features (13 total):**
  * **Activity Metrics:** `TotalSteps`, `TotalDistance`, `Calories`. (Captures overall physical output).
  * **Intensity Metrics:** `VeryActiveMinutes`, `FairlyActiveMinutes`, `LightlyActiveMinutes`, `SedentaryMinutes`. (Crucial for understanding *how* the user burned calories).
  * **Sleep Metrics:** `TotalMinutesAsleep`, `TotalTimeInBed`. (Captures recovery duration).
  * **Cardiovascular:** `RestingHeartRate`. (A vital indicator of baseline cardiovascular fitness and stress).
* **Engineered Features:**
  * `SleepEfficiency`: Calculated as `TotalMinutesAsleep` / `TotalTimeInBed`. *Why it's important:* A user might be in bed for 10 hours but only sleep for 5. Efficiency is a better metric for sleep quality than raw duration.
  * `ActiveMinutes`: Sum of all active minutes. 
  * `ActivityBalance`: Calculated as `ActiveMinutes` / `(SedentaryMinutes + 1)`. *Why it's important:* It directly measures the ratio of movement to inactivity, providing a single metric for a user's lifestyle balance.

---

## 3. DATA PREPROCESSING

* **Missing Value Handling:** Missing critical identifiers (`Id`, `date`) are dropped. Missing physiological metrics (like `TotalMinutesAsleep` and `RestingHeartRate`) are filled with the **median** value to prevent skewed distributions.
* **Normalization / Standardization:** 
  * **`StandardScaler`** is applied to ensure every feature has a mean of 0 and a variance of 1. 
  * *Why necessary:* Distance-based algorithms like K-Means calculate the Euclidean distance between points. Without scaling, a feature like `TotalSteps` (values ~10,000) would completely overpower `SleepEfficiency` (values ~0.85), ruining the clustering.
* **Feature Engineering:** We merged separate datasets (Activity, Sleep, Heart Rate) on `Id` and `date`, and created the new composite metrics (`SleepEfficiency`, `ActivityBalance`) to feed richer data to the models.
* **Dimensionality Reduction:** **PCA (Principal Component Analysis)** with `n_components=2` is used strictly for **visualization**. It projects the 13-dimensional scaled data into a 2D space so we can plot and see the clusters on the frontend dashboard.

---

## 4. UNSUPERVISED LEARNING EXPLANATION

* **Definition:** A branch of machine learning that learns from test data that has not been labeled, classified or categorized. It identifies commonalities, hidden structures, and patterns in the data.
* **Why Supervised Learning is NOT used:** Supervised learning requires a "target" variable (e.g., a column explicitly labeling a row as "Healthy" or "Unhealthy"). In real-world wearable data, these labels do not exist. We don't know the exact health status of the users, so we must rely on Unsupervised Learning to discover the groups naturally.
* **Application in this project:**
  1. **Clustering:** Groups daily logs into distinct profiles (e.g., the "Highly Active but Poor Sleep" cluster vs. the "Sedentary" cluster).
  2. **Anomaly Detection:** Finds specific days where a user's metrics wildly deviate from the norm, indicating a potential illness, extreme stress, or sensor failure.

---

## 5. TECHNIQUES & MODELS USED

### K-Means Clustering (Primary Model)
* **Definition/How it works:** Partitions data into *K* distinct clusters by iteratively assigning points to the nearest cluster centroid, and then recalculating the centroid based on the points assigned to it.
* **Why used:** It is fast, highly scalable, and highly interpretable, making it excellent for creating distinct user profiles.
* **Pros:** Computationally efficient; easy to understand.
* **Cons:** Assumes clusters are spherical and equally sized; highly sensitive to outliers; requires you to manually define *K* beforehand.

### Gaussian Mixture Model (GMM)
* **Definition:** A probabilistic model that assumes data is generated from a mixture of a finite number of Gaussian (normal) distributions.
* **Why used:** For "soft clustering." Instead of definitively assigning a point to one cluster, GMM provides the *probability* that a point belongs to each cluster.
* **Pros:** Can model elliptical (oval) cluster shapes, unlike K-Means which enforces circles.
* **Cons:** Computationally heavier and prone to converging on local optima.

### DBSCAN (Density-Based Clustering)
* **Definition:** Groups together points that are closely packed together (high density), marking points in low-density regions as noise/outliers.
* **Why used:** To see if the data naturally forms arbitrary shapes and to automatically filter out noise without forcing every point into a cluster.
* **Pros:** Does not require specifying the number of clusters (*K*); naturally identifies and isolates outliers.
* **Cons:** Struggles if clusters have varying densities; highly sensitive to its hyperparameters (`eps` and `min_samples`).

### Agglomerative Hierarchical Clustering
* **Definition:** A bottom-up approach that treats each data point as a single cluster, then successively merges the closest pairs of clusters until all points are in one massive tree (dendrogram).
* **Why used:** To understand the hierarchical relationship between different sub-segments of users.

### Isolation Forest (Anomaly Detection)
* **Definition:** An ensemble algorithm that isolates anomalies instead of profiling normal data points. It randomly selects a feature and a split value. 
* **Why used:** Standard clustering algorithms treat anomalies as noise. Isolation Forest is specifically designed to assign an "anomaly score" to flag highly irregular days.
* **Pros:** Works excellently with high-dimensional tabular data; fast and requires little memory.

---

## 6. FEATURE SELECTION

* **Selected Features:** The 13 final features generated in the `build_feature_table` pipeline.
* **Why chosen:** They were selected via domain knowledge. To define a "health trajectory", you must account for output (Steps/Calories), recovery (Sleep time and efficiency), and baseline strain (Resting Heart Rate). 
* **Feature Importance Logic:** While Unsupervised Learning doesn't calculate explicit "feature weights" like a Random Forest regressor, we can analyze the PCA `explained_variance_ratio_` to confirm that the selected features contain enough variance to effectively separate the data. Furthermore, analyzing the cluster centroids (averages) tells us which features are driving the segmentation.

---

## 7. MODEL WORKFLOW (PIPELINE)

1. **Data Ingestion:** Load raw CSV files (Activity, Sleep, Heart Rate).
2. **Preprocessing:** Merge datasets on `Id` and `date`. Drop unmatchable rows. Fill NaNs with medians.
3. **Feature Engineering:** Compute `SleepEfficiency`, `ActiveMinutes`, and `ActivityBalance`.
4. **Scaling:** Pass the 13 features through `StandardScaler` to generate an `x_scaled` matrix.
5. **Clustering:** Feed `x_scaled` into K-Means, GMM, DBSCAN, and Hierarchical models to generate cluster labels. The "Elbow Method" is calculated simultaneously to evaluate optimal *K*.
6. **Anomaly Detection:** Feed `x_scaled` into the `IsolationForest` pipeline to label rows as "Normal" or "Anomaly" and calculate the `anomaly_score`.
7. **Projection & Output:** Apply PCA to reduce the 13 dimensions to `PC1` and `PC2`. Export the data, labels, and coordinates to the frontend via the FastAPI backend.

---

## 8. EVALUATION METRICS

Because we have no ground truth labels, we evaluate models based on how "dense" and "separated" the clusters are.

* **Silhouette Score:**
  * **Formula/Meaning:** Measures how similar a point is to its own cluster (cohesion) compared to other clusters (separation). Ranges from -1 to +1.
  * **Interpretation:** A high score (> 0.5) means clusters are dense and well-separated. A score near 0 indicates overlapping clusters. Negative scores mean points were assigned to the wrong cluster.
* **Davies-Bouldin Index:**
  * **Formula/Meaning:** Calculates the ratio of within-cluster distances to between-cluster distances.
  * **Interpretation:** **Lower is better**. A low score means the clusters are tight (low within-cluster scatter) and far apart from each other.
* **Calinski-Harabasz Score (Variance Ratio Criterion):**
  * **Formula/Meaning:** The ratio of the sum of between-cluster dispersion and within-cluster dispersion. 
  * **Interpretation:** **Higher is better**. Indicates well-defined clusters.
* **Anomaly Metrics:**
  * `anomaly_rate`: The percentage of data points flagged as anomalies (usually configured around 6% via the `contamination` parameter).

---

## 9. RESULTS & INSIGHTS

* **What clusters represent:** By looking at the cluster centroids (averages), we typically find profiles such as:
  1. **The Athletes (High Activity):** High Steps, high Calories, low Resting Heart Rate.
  2. **The Sedentary (Low Activity):** High SedentaryMinutes, low ActivityBalance, often poorer SleepEfficiency.
  3. **The Balanced (Average):** Average metrics across the board.
* **What anomalies represent:** Days where the algorithm detects highly unnatural combinations. For example: A day with 15,000 steps but only 2 hours of sleep, or a day with 0 steps but an abnormally high resting heart rate (potentially indicating the user was sick in bed).
* **Business Insights:** Insurance companies could use the "Sedentary" cluster to target preventative health interventions, while fitness apps could trigger an alert when a user falls into the "Anomaly" category, asking if they are feeling unwell.

---

## 10. VISUALIZATION

* **How results are visualized:** The system features a modern React/Next.js frontend. It visualizes the high-dimensional data using **2D PCA Scatter Plots**. Points are color-coded by their assigned cluster. It also includes bar charts for comparing cluster centroids and line charts for the Elbow method.
* **Why visualization is important:** It is impossible for a human to conceptualize 13-dimensional space. PCA projection allows stakeholders, doctors, or business users to visually verify that the ML model has successfully separated users into distinct, logical groups. 

---

## 11. ADVANTAGES OF YOUR APPROACH

* **Holistic Feature Set:** By fusing activity, sleep, and cardiovascular data, the model understands the user's total lifestyle rather than just how many steps they took.
* **Robust, Production-Ready Pipeline:** The pipeline automatically handles missing data, ensures proper scaling, calculates mathematical evaluation metrics, and serves predictions via a REST API. It is not just a messy Jupyter notebook.
* **Multi-Model Evaluation:** Rather than blindly trusting K-Means, the pipeline compares K-Means, GMM, DBSCAN, and Hierarchical clustering simultaneously to ensure the most mathematically sound grouping.

---

## 12. LIMITATIONS

* **Independent Days:** The current clustering models treat every day as an independent data point. It does not look at the sequential "time-series" nature of the data (e.g., it doesn't easily capture the *trend* of a user slowly becoming more sedentary over 3 months).
* **Hyperparameter Dependency:** DBSCAN relies heavily on manually tuning the `eps` parameter, and Isolation Forest requires a manually defined `contamination` rate.
* **Information Loss in PCA:** Visualizing the data requires reducing 13 dimensions down to 2, which inherently discards a percentage of the variance (data information).

---

## 13. FUTURE IMPROVEMENTS

* **Time-Series Specific Clustering:** Implement algorithms like `tslearn` utilizing **Dynamic Time Warping (DTW)**. This would allow the system to cluster users based on the *shape and sequence* of their long-term trajectory, rather than just daily averages.
* **Deep Learning Autoencoders:** Replace PCA with Neural Network Autoencoders for non-linear dimensionality reduction, which often preserves more variance and creates better visualizations.
* **Predictive Forecasting:** Add a supervised component (like LSTMs or Facebook Prophet) trained on the clusters to predict what a user's health metrics will look like next week.

---

## 14. VIVA QUESTIONS & ANSWERS

**Q1: Why did you choose Unsupervised Learning for this project instead of Supervised Learning?**
> **Answer:** Because wearable health data lacks predefined ground-truth labels (like explicit markers for "Healthy" or "Sick"). We needed the algorithm to naturally discover inherent behavioral groups and outliers without human bias or manual data labeling.

**Q2: What is the significance of the `SleepEfficiency` and `ActivityBalance` features you engineered?**
> **Answer:** Raw metrics can be misleading. A user might spend 10 hours in bed but only sleep for 4. `SleepEfficiency` accounts for this. Similarly, `ActivityBalance` gives a mathematical ratio of movement to sitting, which is a much stronger predictor of lifestyle habits than just looking at `TotalSteps` in isolation.

**Q3: Why must the data be standardized using `StandardScaler` before applying K-Means?**
> **Answer:** K-Means calculates the Euclidean distance between data points. If we don't scale the data, features with large numeric magnitudes (like Steps: ~10,000) will mathematically dominate the distance calculation over features with small magnitudes (like SleepEfficiency: ~0.85). Scaling ensures all features contribute equally to the clustering.

**Q4: How did you determine the optimal number of clusters (K) for K-Means?**
> **Answer:** By generating models for K=2 through 8 and analyzing two metrics: The **Elbow Method** (plotting inertia to find the point of diminishing returns) and the **Silhouette Score**. The point where the inertia curve bends and the Silhouette Score peaks indicates the optimal K.

**Q5: In what specific scenario does DBSCAN outperform K-Means in your project?**
> **Answer:** K-Means assumes clusters are spherical and forces every single data point into a cluster. If user behaviors form irregular, non-spherical shapes, or if the dataset contains a lot of noisy, extreme outliers, DBSCAN performs better because it groups purely by density and inherently isolates noise points instead of forcing them into a cluster.

**Q6: How does the Isolation Forest algorithm detect anomalies in this health data?**
> **Answer:** Isolation Forest builds decision trees by randomly selecting features and random split values. Because anomalies (like a day with 120 resting HR and 0 steps) are distinct from the dense normal data, they require far fewer splits to be "isolated" in the tree. The shorter the path length to isolate a point, the higher its anomaly score.

**Q7: What does the Silhouette Score signify, and what is considered a good value?**
> **Answer:** It measures how cohesive a cluster is (points are close to each other) and how separated it is from other clusters. It ranges from -1 to 1. A score above 0.5 generally indicates reasonable, distinct cluster separation, while a score near 0 means clusters are overlapping.

**Q8: How did you visualize the 13-dimensional feature space on a 2D dashboard?**
> **Answer:** I used Principal Component Analysis (PCA). PCA applies a linear transformation to reduce the 13 dimensions down to 2 principal components (`PC1` and `PC2`) that mathematically capture the maximum possible variance in the data. These are then plotted as X and Y coordinates.

**Q9: What is the main drawback of using PCA for dimensionality reduction in this context?**
> **Answer:** PCA is a linear algorithm, so it might fail to capture complex non-linear relationships in physiological data. Additionally, reducing 13 dimensions to 2 guarantees that a certain percentage of the original data's variance (information) is lost.

**Q10: If you had more time, how would you improve the modeling pipeline?**
> **Answer:** I would implement sequence-based time-series clustering using `tslearn` and Dynamic Time Warping (DTW). This would allow the model to cluster users based on their evolving habits and trends over multiple weeks, rather than evaluating every single day as an independent, static data point.
