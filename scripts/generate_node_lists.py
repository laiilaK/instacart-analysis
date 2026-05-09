import pandas as pd
import time
import os
import utils

def main():
    start = time.time()
    print("--- Generating Specific Node Lists for V1, V2, and V3 ---")
    
    print("Loading original complete node_list.csv...")
    nodes_df = pd.read_csv(os.path.join(utils.PROCESSED_DATA_DIR, "node_list.csv"))
    print(f"Total original nodes: {len(nodes_df)}")
    
    versions = [
        ("v1", os.path.join(utils.PROCESSED_DATA_DIR, "edge_list.csv")),
        ("v2", os.path.join(utils.PROCESSED_DATA_DIR, "v2_edges.csv")),
        ("v3", os.path.join(utils.PROCESSED_DATA_DIR, "v3_edges.csv"))
    ]
    
    for v_name, edge_path in versions:
        print(f"\nProcessing {v_name}...")
        try:
            # Read only source and target to save memory and time
            edges = pd.read_csv(edge_path, usecols=['source', 'target'])
            
            # Get unique nodes present in these edges
            unique_nodes = set(edges['source']).union(set(edges['target']))
            print(f"Unique nodes in {v_name} edges: {len(unique_nodes)}")
            
            # Filter the master node list
            filtered_nodes = nodes_df[nodes_df['product_id'].isin(unique_nodes)]
            
            # Save to specific csv
            output_path = os.path.join(utils.PROCESSED_DATA_DIR, f"{v_name}_nodes.csv")
            filtered_nodes.to_csv(output_path, index=False)
            print(f"Saved {v_name} node list with {len(filtered_nodes)} rows to {output_path}")
            
        except Exception as e:
            print(f"Error processing {v_name}: {e}")

    print(f"\nDone in {time.time() - start:.2f} seconds.")

if __name__ == '__main__':
    main()
