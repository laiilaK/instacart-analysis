import streamlit as st
import pandas as pd
import networkx as nx
import os
import sys
import community as community_louvain
from pyvis.network import Network
import streamlit.components.v1 as html
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# --- PATH CONFIGURATION ---
# Correctly handle paths when running from dashboard/app.py
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(os.path.join(project_root, 'scripts'))

try:
    import utils
except ImportError:
    st.error(f"Could not find scripts/utils.py at {os.path.join(project_root, 'scripts')}")

# Static images directory
FIGURES_DIR = os.path.join(project_root, "outputs", "figures")

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Instacart Network Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #161b22;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #238636;
        color: white;
    }
    .stat-card {
        background-color: #161b22;
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #30363d;
        text-align: center;
        transition: transform 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        border-color: #58a6ff;
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

# --- CACHED DATA LOADING ---
@st.cache_resource
def get_graph(version="V3"):
    try:
        return utils.load_processed_graph(version)
    except Exception as e:
        st.error(f"Error loading graph: {e}")
        return nx.Graph()

@st.cache_data
def filter_graph(_G_raw, weight_threshold):
    if weight_threshold == 0:
        return _G_raw.copy()
    
    G = _G_raw.copy()
    edges_to_remove = [(u, v) for u, v, d in G.edges(data=True) if d.get('weight', 0) < weight_threshold]
    G.remove_edges_from(edges_to_remove)
    G.remove_nodes_from(list(nx.isolates(G)))
    return G

@st.cache_data
def calculate_centrality(_G, measure, k_betweenness=50):
    if measure == "Degree":
        return nx.degree_centrality(_G)
    elif measure == "Betweenness":
        return nx.betweenness_centrality(_G, k=min(_G.number_of_nodes(), k_betweenness))
    elif measure == "Closeness":
        return nx.closeness_centrality(_G)
    else:
        try:
            return nx.eigenvector_centrality(_G, max_iter=1000)
        except:
            return nx.degree_centrality(_G)

@st.cache_data
def get_louvain_communities(_G):
    partition = community_louvain.best_partition(_G)
    modularity = community_louvain.modularity(partition, _G)
    return partition, modularity

# --- SIDEBAR ---
st.sidebar.title("Control Panel")
st.sidebar.markdown("Adjust parameters for network visualization and statistical analysis.")

weight_thresh = st.sidebar.slider("Min Edge Weight (Co-occurrence)", 0, 50, 0, help="Filter out associations that appear less than this many times.")
top_n = st.sidebar.slider("Top-N Selector", 5, 100, 20, help="Number of nodes to show in rankings and charts.")

st.sidebar.divider()
st.sidebar.info("Graph V3 (Association Rules) is used for this dashboard to ensure statistical significance.")

# Load and filter graph
G_base = get_graph("V3")
G = filter_graph(G_base, weight_thresh)

# --- HELPER FUNCTIONS ---
def draw_pyvis(G_sub, height="600px"):
    net = Network(height=height, width="100%", bgcolor="#0e1117", font_color="white", notebook=False)
    
    for node, attrs in G_sub.nodes(data=True):
        label = attrs.get('product_name', str(node))
        color = attrs.get('color', '#3498db')
        title = f"<b>{label}</b><br>ID: {node}"
        if 'community' in attrs:
            title += f"<br>Community: {attrs['community']}"
        net.add_node(node, label=label, title=title, color=color, size=20)
    
    for u, v, d in G_sub.edges(data=True):
        weight = d.get('weight', 1)
        net.add_edge(u, v, value=weight, title=f"Co-occurrence: {weight}", color="#586e75")
    
    # Efficient physics for faster rendering
    net.toggle_physics(False)
    net.set_options("""
    var options = {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "stabilization": {
          "enabled": true,
          "iterations": 100
        }
      }
    }
    """)
    
    import uuid
    filename = os.path.join(current_dir, f"graph_{uuid.uuid4().hex}.html")
    net.save_graph(filename)
    
    with open(filename, 'r', encoding='utf-8') as f:
        html.html(f.read(), height=int(height[:-2]) + 50)
    
    os.remove(filename)

# --- MAIN DASHBOARD ---
st.title("Network Analytics Dashboard")
st.markdown("Quantifying product associations and behavioral shopping patterns.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Network Overview", 
    "Centrality Analysis", 
    "Community Detection", 
    "Link Prediction",
    "Research Reports"
])

# --- TAB 1: OVERVIEW ---
with tab1:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("Interactive Product Network")
        if G.number_of_nodes() > 0:
            G_viz = G
            if G.number_of_nodes() > 500:
                LCC_nodes = max(nx.connected_components(G), key=len)
                G_viz = G.subgraph(LCC_nodes).copy()
            draw_pyvis(G_viz)
        else:
            st.error("No nodes match current filter.")
    with col2:
        st.subheader("Stats Panel")
        st.markdown(f"""
            <div class="stat-card">
                <h3 style='margin:0;'>Nodes</h3><h2 style='color:#238636;'>{G.number_of_nodes()}</h2>
            </div><br>
            <div class="stat-card">
                <h3 style='margin:0;'>Edges</h3><h2 style='color:#238636;'>{G.number_of_edges()}</h2>
            </div><br>
            <div class="stat-card">
                <h3 style='margin:0;'>Density</h3><h2 style='color:#238636;'>{nx.density(G):.4f}</h2>
            </div>
        """, unsafe_allow_html=True)
        st.write(f"**Connected Components:** {nx.number_connected_components(G)}")

# --- TAB 2: CENTRALITY ---
with tab2:
    st.header("Centrality & Influence")
    cent_measure = st.selectbox("Select Centrality Measure", ["Degree", "Betweenness", "Closeness", "Eigenvector"])
    if G.number_of_nodes() > 0:
        with st.spinner("Computing centrality metrics..."):
            scores = calculate_centrality(G, cent_measure)
        
        top_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        df_cent = pd.DataFrame(top_scores, columns=["node_id", "score"])
        df_cent['Product Name'] = df_cent['node_id'].apply(lambda x: G.nodes[x].get('product_name', f"ID: {x}"))
        
        col_c1, col_c2 = st.columns([1, 1])
        with col_c1:
            st.bar_chart(df_cent.set_index('Product Name')['score'])
        with col_c2:
            G_cent = G.copy()
            norm = mcolors.Normalize(vmin=min(scores.values()), vmax=max(scores.values()))
            colormap = plt.get_cmap('viridis')
            for node in G_cent.nodes():
                hex_color = mcolors.to_hex(colormap(norm(scores.get(node, 0))))
                G_cent.nodes[node]['color'] = hex_color
            draw_pyvis(G_cent.subgraph([n for n, s in top_scores] + list(set([neighbor for n, s in top_scores for neighbor in G.neighbors(n)]))), height="400px")

# --- TAB 3: COMMUNITIES ---
with tab3:
    st.header("Community Detection")
    if st.button("Execute Louvain Partitioning"):
        if G.number_of_nodes() > 0:
            with st.spinner("Analyzing graph structure..."):
                partition, modularity = get_louvain_communities(G)
            
            nx.set_node_attributes(G, partition, 'community')
            st.success(f"Modularity: {modularity:.4f}")
            colors = list(mcolors.TABLEAU_COLORS.values())
            for node, cid in partition.items(): G.nodes[node]['color'] = colors[cid % len(colors)]
            draw_pyvis(G)
        else: st.error("Empty graph.")

# --- TAB 4: PREDICTION ---
with tab4:
    st.header("Link Prediction")
    st.markdown("Predictive modeling for potential product associations based on network topology.")
    
    if st.button("Generate Link Predictions"):
        if G.number_of_nodes() > 1:
            with st.spinner("Processing prediction algorithms..."):
                preds = sorted(list(nx.adamic_adar_index(G)), key=lambda x: x[2], reverse=True)[:top_n]
            if preds:
                res_data = [{"Product A": G.nodes[u].get('product_name', u), "Product B": G.nodes[v].get('product_name', v), "Score": round(s, 4)} for u, v, s in preds]
                st.subheader(f"Top {top_n} Predicted Associations")
                st.table(pd.DataFrame(res_data))
            else:
                st.warning("No high-probability links predicted with current topology.")

# --- TAB 5: STATIC REPORTS ---
with tab5:
    st.header("Technical Research Reports")
    st.markdown("Static analytical outputs from the primary research pipeline.")
    
    # Grid of images
    img_files = [
        ("v3_comparison_with_legends.png", "Multi-Metric Centrality Comparison"),
        ("link_pred_roc_curves.png", "Link Prediction ROC Curves"),
        ("v3_communities_network.png", "Louvain Community Network"),
        ("v3_network_dept_map_improved.png", "Departmental Alignment Map"),
        ("degree_dist.png", "Network Degree Distribution"),
        ("v3_community_size_dist.png", "Community Size Distribution")
    ]
    
    cols = st.columns(2)
    for i, (filename, caption) in enumerate(img_files):
        img_path = os.path.join(FIGURES_DIR, filename)
        if os.path.exists(img_path):
            cols[i % 2].image(img_path, caption=caption, use_container_width=True)
        else:
            cols[i % 2].warning(f"Image {filename} not found in outputs/figures/.")
