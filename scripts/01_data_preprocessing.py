import pandas as pd
import os
import time
from collections import defaultdict, Counter
import csv
import utils

def main():
    start_time = time.time()
    
    os.makedirs(utils.PROCESSED_DATA_DIR, exist_ok=True)
    
    print("--- Step 1: Processing Edges ---")
    print("Reading order_products__prior.csv and grouping by order...")
    
    # We will use csv reader for low memory footprint
    order_to_products = defaultdict(list)
    
    with open(os.path.join(utils.RAW_DATA_DIR, "order_products__prior.csv"), "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        order_idx = header.index("order_id")
        product_idx = header.index("product_id")
        
        for row in reader:
            order_id = row[order_idx]
            product_id = int(row[product_idx])
            order_to_products[order_id].append(product_id)
            
    print(f"Loaded {len(order_to_products)} orders. Generating combinations...")
    
    edge_weights = Counter()
    
    # Process combinations
    count = 0
    for products in order_to_products.values():
        count += 1
        if count % 500000 == 0:
            print(f"Processed {count} orders...")
        
        # Sort products to ensure (A, B) and (B, A) are treated the same, where A < B
        products.sort()
        # manual combination logic to be fast
        length = len(products)
        for i in range(length):
            for j in range(i+1, length):
                # Using tuple as key for Counter
                edge_weights[(products[i], products[j])] += 1
                
    print(f"Generated {len(edge_weights)} unique edges. Saving to data/processed/edge_list.csv...")
    
    with open(os.path.join(utils.PROCESSED_DATA_DIR, "edge_list.csv"), "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "weight"])
        for (u, v), weight in edge_weights.items():
            writer.writerow([u, v, weight])
            
    # Free memory
    del order_to_products
    del edge_weights
    
    print("\n--- Step 2: Processing Nodes ---")
    print("Loading products, aisles, and departments...")
    products = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, "products.csv"))
    aisles = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, "aisles.csv"))
    departments = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, "departments.csv"))
    
    print("Merging metadata...")
    nodes = products.merge(aisles, on="aisle_id", how="left").merge(departments, on="department_id", how="left")
    
    print(f"Total products available: {len(nodes)}. Saving to data/processed/node_list.csv...")
    nodes.to_csv(os.path.join(utils.PROCESSED_DATA_DIR, "node_list.csv"), index=False)
    
    elapsed = time.time() - start_time
    print(f"\nPreprocessing complete in {elapsed:.2f} seconds!")

if __name__ == "__main__":
    main()
