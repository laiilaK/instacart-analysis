import pandas as pd
import networkx as nx
import os

# Define absolute paths dynamically based on the location of utils.py
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

def load_processed_graph(version="V3"):
    """
    Loads the preprocessed node and edge lists and constructs a NetworkX graph.
    Assumes 01b_sparsification.py has already been run.
    """
    if version == "V1":
        edge_path = os.path.join(PROCESSED_DATA_DIR, "edge_list.csv")
    elif version == "V2":
        edge_path = os.path.join(PROCESSED_DATA_DIR, "v2_edges.csv")
    elif version == "V3":
        edge_path = os.path.join(PROCESSED_DATA_DIR, "v3_edges.csv")
    else:
        raise ValueError("version must be V1, V2, or V3")
        
    node_path = os.path.join(PROCESSED_DATA_DIR, "node_list.csv")
    
    if not os.path.exists(edge_path) or not os.path.exists(node_path):
        raise FileNotFoundError("Processed CSVs not found. Please run 01_data_preprocessing.py and 01b_sparsification.py first.")
        
    print(f"Loading nodes and edges for {version}...")
    nodes_df = pd.read_csv(node_path)
    edges_df = pd.read_csv(edge_path)
    
    print(f"Constructing graph {version}...")
    
    # Initialize undirected graph with edges
    G = nx.from_pandas_edgelist(edges_df, source='source', target='target', edge_attr=True, create_using=nx.Graph)
    
    # Add nodes that might not have edges in this sparsified version, and add attributes
    node_attr = nodes_df.set_index('product_id').to_dict('index')
    G.add_nodes_from(node_attr.keys())
    nx.set_node_attributes(G, node_attr)
    
    print(f"{version} Graph loaded with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G

def get_node_metadata(G, node_id):
    """Helper to safely retrieve node attributes."""
    if G.has_node(node_id):
        return G.nodes[node_id]
    return {}

# --- RECOMMENDATION ENGINE (FOR DASHBOARD & NOTEBOOKS) ---

def recommend_approach_A(product_id, G_lcc, products_df, top_k=10):
    """Recommend via aisle → department hierarchy."""
    meta = products_df[products_df['product_id'] == product_id]
    if meta.empty:
        return []

    target_aisle = meta.iloc[0]['aisle_id']
    target_dept = meta.iloc[0]['department_id']
    
    # Get global popularity (degree) in LCC for ranking
    strength = dict(G_lcc.degree(weight='weight'))

    # Try aisle first
    candidates = [
        n for n in G_lcc.nodes()
        if G_lcc.nodes[n].get('aisle_id') == target_aisle
    ]

    # Fall back to department if aisle is too small
    if len(candidates) < top_k:
        candidates_dept = [
            n for n in G_lcc.nodes()
            if G_lcc.nodes[n].get('department_id') == target_dept
        ]
        candidates = list(set(candidates) | set(candidates_dept))

    # Rank by strength (popularity) in the graph
    ranked = sorted(candidates, key=lambda n: strength.get(n, 0), reverse=True)
    # Remove itself if it happens to be in LCC
    ranked = [r for r in ranked if r != product_id]
    return ranked[:top_k]

def recommend_approach_B(product_id, order_products_df, lcc_nodes_set, top_k=10):
    """Recommend via raw order co-occurrence."""
    orders_with_product = set(order_products_df[order_products_df['product_id'] == product_id]['order_id'])

    if not orders_with_product:
        return []

    co_ordered = order_products_df[
        order_products_df['order_id'].isin(orders_with_product) &
        (order_products_df['product_id'] != product_id) &
        (order_products_df['product_id'].isin(lcc_nodes_set))
    ]

    ranked = (
        co_ordered['product_id']
        .value_counts()
        .head(top_k)
        .index
        .tolist()
    )
    return ranked

def recommend_approach_C(product_id, order_products_df, lcc_nodes_set, reorder_rates_ser, top_k=10, alpha=0.6):
    """Recommend via co-occurrence + reorder rate composite score."""
    orders_with_product = set(order_products_df[order_products_df['product_id'] == product_id]['order_id'])
    if not orders_with_product:
        return []

    co_ordered = order_products_df[
        order_products_df['order_id'].isin(orders_with_product) &
        (order_products_df['product_id'] != product_id) &
        (order_products_df['product_id'].isin(lcc_nodes_set))
    ]

    co_counts = co_ordered['product_id'].value_counts().reset_index()
    co_counts.columns = ['product_id', 'co_count']

    if co_counts.empty:
        return []

    max_count = co_counts['co_count'].max()
    co_counts['co_count_norm'] = co_counts['co_count'] / max_count
    co_counts['reorder_rate'] = co_counts['product_id'].map(reorder_rates_ser).fillna(0)
    co_counts['score'] = (alpha * co_counts['co_count_norm'] + (1 - alpha) * co_counts['reorder_rate'])

    ranked = co_counts.nlargest(top_k, 'score')['product_id'].tolist()
    return ranked
