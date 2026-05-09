# Instacart Social Network Analysis (SNA)

This project performs a comprehensive Social Network Analysis on the Instacart Market Basket dataset. By modeling products as nodes and their co-occurrences in orders as edges, we uncover structural patterns in consumer behavior, identify product communities, and predict future co-purchases.

## Project Overview

The project is divided into several analytical phases:
1.  **Data Preprocessing & Sparsification:** Converting raw order data into edge lists and pruning the network using Association Rule mining (Support and Lift).
2.  **Graph Metrics:** Evaluating the topology (density, clustering, degree distribution) of different graph versions.
3.  **Centrality Comparison:** Identifying the most influential products using Degree, Betweenness, and Eigenvector centralities.
4.  **Community Detection:** Clustering products into behavioral shopping groups using the Louvain algorithm.
5.  **Link Prediction:** Evaluating how well network structure can predict future product associations using heuristics (Jaccard, Adamic-Adar) and machine learning (Random Forest).

## Directory Structure

*   `data/`: Contains raw CSV files (products, aisles, departments, orders).
*   `notebooks/`:
    *   `01_eda_and_graph_construction.ipynb`: Initial exploration.
    *   `02_graph_metrics_comparison.ipynb`: Topological analysis.
    *   `03_centrality_comparison.ipynb`: Node importance analysis.
    *   `04_community_analysis.ipynb`: Behavioral clustering.
    *   `05_link_prediction.ipynb`: Predictive modeling.
*   `scripts/`:
    *   `01_data_preprocessing.py`: Generates the raw edge list.
    *   `01b_sparsification.py`: Filters edges based on frequency and association rules.
    *   `utils.py`: Shared helper functions and path configurations.
*   `outputs/`: Stores generated figures, CSV reports, and result summaries.
*   `report.tex`: Final comprehensive research report in LaTeX format.

## Installation

1.  Clone the repository.
2.  Install the required dependencies:
    ```bash
    pip install pandas numpy networkx matplotlib seaborn scikit-learn
    ```
3.  Ensure the Instacart dataset (CSV files) is placed in the `data/` directory.

## Usage

1.  Run the preprocessing scripts to build the graph:
    ```bash
    python scripts/01_data_preprocessing.py
    python scripts/01b_sparsification.py
    ```
2.  Explore the analysis step-by-step through the Jupyter notebooks in the `notebooks/` directory.
3.  View the final summary data and visualizations in the `outputs/` folder.

## Key Results

*   **Network Sparsification:** Reduced the graph from 40M edges (V1) to ~1,800 statistically significant edges (V3), improving interpretability.
*   **Communities:** Discovered distinct shopping clusters (e.g., Produce Staples, Greek Yogurt enthusiasts, Beverages) that go beyond administrative categories.
*   **Prediction:** Achieved an AUC-ROC of **0.97** using a Random Forest classifier for link prediction on the association-rule graph.
