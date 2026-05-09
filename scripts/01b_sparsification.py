import pandas as pd
import numpy as np
import os
import utils
import time

def main():
    print("--- Sparsification & Association Rule Pruning ---")
    start = time.time()
    
    # 1. Compute product frequencies and total orders
    print("Loading order_products__prior.csv to compute frequencies...")
    orders_df = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, "order_products__prior.csv"), usecols=['order_id', 'product_id'])
    total_orders = orders_df['order_id'].nunique()
    product_counts = orders_df['product_id'].value_counts().to_dict()
    print(f"Total Unique Orders: {total_orders}")
    
    del orders_df # Free memory
    
    # 2. Load the raw edges
    print("Loading raw edge_list.csv (Graph V1)...")
    edges_df = pd.read_csv(os.path.join(utils.PROCESSED_DATA_DIR, "edge_list.csv"))
    print(f"Raw edges: {len(edges_df)}")
    
    # 3. Create V2 (Frequency Filtered)
    print("Generating Graph V2 (weight >= 5)...")
    v2_edges = edges_df[edges_df['weight'] >= 5]
    print(f"V2 edges: {len(v2_edges)}")
    v2_edges.to_csv(os.path.join(utils.PROCESSED_DATA_DIR, "v2_edges.csv"), index=False)
    
    # 4. Create V3 (Association Rules)
    print("Generating Graph V3 (Support > 0.001, Lift > 1.2)...")
    # Support = weight / total_orders
    edges_df['support'] = edges_df['weight'] / total_orders
    
    # Lift = Support / (P(A) * P(B))
    # P(A) = freq(A) / total_orders
    # Vectorized computation:
    # First map frequencies
    freq_a = edges_df['source'].map(product_counts)
    freq_b = edges_df['target'].map(product_counts)
    
    prob_a = freq_a / total_orders
    prob_b = freq_b / total_orders
    
    edges_df['lift'] = edges_df['support'] / (prob_a * prob_b)
    
    v3_edges = edges_df[(edges_df['support'] > 0.001) & (edges_df['lift'] > 1.2)]
    print(f"V3 edges: {len(v3_edges)}")
    v3_edges.to_csv(os.path.join(utils.PROCESSED_DATA_DIR, "v3_edges.csv"), index=False)
    
    print(f"Sparsification complete in {time.time() - start:.2f} seconds.")

if __name__ == '__main__':
    main()
