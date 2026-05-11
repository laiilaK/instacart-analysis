# Instacart Social Network Analysis (SNA)

This project performs a comprehensive Social Network Analysis on the Instacart Market Basket dataset. By modeling products as nodes and their co-occurrences in orders as edges, we uncover structural patterns in consumer behavior, identify product communities, and predict future co-purchases.

---

## Getting Started

### 1. Dataset Download (Step-by-Step)
This project requires the **Instacart Market Basket Analysis** dataset from Kaggle.

1.  **Go to Kaggle**: Visit the [Instacart Market Basket Analysis](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset) page.
2.  **Download Files**: Download the following CSV files:
    *   `aisles.csv`
    *   `departments.csv`
    *   `order_products__prior.csv`
    *   `orders.csv`
    *   `products.csv`
3.  **Setup Directory**: Create a folder named `data/raw/` in the project root.
4.  **Place Files**: Unzip and place all downloaded CSV files into `data/raw/`. 

> [!IMPORTANT]
> The scripts expect the files in `data/raw/`. Ensure the filenames match the list above exactly.

### 2. Installation
Install the required Python libraries:
```bash
pip install -r requirements.txt
```
---

## Project Structure

### `data/`
This is where all data lives. It is split into:
-   `raw/`: The original Kaggle CSVs.
-   `processed/`: Generated files (like `v3_edges.csv`) created by the scripts.

### `scripts/`
Core data processing logic. Run these in order to build the network:
1.  `01_data_preprocessing.py`: Builds the initial massive co-purchase graph (V1).
2.  `01b_sparsification.py`: Prunes the graph using Association Rules (Support/Lift) to create the V3 graph.
3.  `utils.py`: Shared helper functions (graph loading, recommendation engine).

### `notebooks/`
Modular analysis of the network:
-   `01_eda_and_graph_construction.ipynb`: Initial data exploration.
-   `02_graph_metrics_comparison.ipynb`: Network topology (density, clustering).
-   `03_centrality_comparison.ipynb`: Identifying influential products.
-   `04_community_analysis.ipynb`: Thematic shopping cluster discovery.
-   `05_link_prediction.ipynb`: Training the Random Forest predictor.
-   `06_isolated_recommendations.ipynb`: Strategies for products outside the LCC.

### `dashboard/`
The interactive control center. 
-   `app.py`: The Streamlit application that visualizes metrics, communities, and the live recommendation engine.

### `outputs/`
-   `figures/`: Generated plots used in the research report.
-   `reports/`: Summaries and metrics in CSV format.

---

## Usage Flow

1.  **Initialize the Graph**:
    ```bash
    python scripts/01_data_preprocessing.py
    python scripts/01b_sparsification.py
    ```
2.  **Launch the Dashboard**:
    ```bash
    streamlit run dashboard/app.py
    ```
3.  **Deep Dive**: Explore the `notebooks/` to see the underlying math and research behind each phase.

---

## Key Results

*   **Sparsification**: Reduced 40M edges to ~1,800 statistically significant associations, making the "core" of consumer behavior visible.
*   **Recommendation Accuracy**: Our hybrid model (Approach C) successfully predicts product affinity for isolated items with an AUC-ROC of **0.98**.

---

## Final Report
A comprehensive research paper documenting the methodology and findings is available in `report.tex`.
