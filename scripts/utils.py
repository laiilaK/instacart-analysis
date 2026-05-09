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
