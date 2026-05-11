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
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(os.path.join(project_root, 'scripts'))

try:
    import utils
except ImportError:
    st.error(f"Could not find scripts/utils.py at {os.path.join(project_root, 'scripts')}")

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
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

/* ── Global Reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #e2e8f0;
}

.main .block-container {
    padding: 2rem 2.5rem;
    max-width: 1400px;
}

/* ── Background ── */
.stApp {
    background-color: #0a0d14;
    background-image:
        radial-gradient(ellipse 80% 40% at 50% -10%, rgba(56,189,248,0.06) 0%, transparent 70%),
        radial-gradient(ellipse 50% 30% at 90% 80%, rgba(99,102,241,0.05) 0%, transparent 60%);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #0d1117;
    border-right: 1px solid #1e2530;
    padding-top: 1.5rem;
}
[data-testid="stSidebar"] .block-container { padding: 1rem 1.25rem; }
[data-testid="stSidebar"] h1 {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 1.25rem;
}

/* Sidebar sliders */
[data-testid="stSlider"] > div > div > div { background-color: #38bdf8 !important; }
[data-testid="stSlider"] > div > div { background-color: #1e2530 !important; }

/* Sidebar divider */
[data-testid="stSidebar"] hr { border-color: #1e2530; }

/* Info box */
.stAlert {
    background-color: #111827 !important;
    border: 1px solid #1e2530 !important;
    border-radius: 8px !important;
    font-size: 0.8rem;
    color: #94a3b8 !important;
}

/* ── Page Title ── */
.page-header {
    display: flex;
    align-items: baseline;
    gap: 1rem;
    margin-bottom: 0.25rem;
}
.page-title {
    font-size: 1.75rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #f1f5f9;
    margin: 0;
}
.page-badge {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 4px;
    padding: 2px 8px;
}
.page-subtitle {
    font-size: 0.875rem;
    color: #475569;
    margin: 0.25rem 0 1.75rem;
}

/* ── Stat Cards ── */
.stat-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 1.5rem;
}
.stat-card {
    background: #0d1117;
    border: 1px solid #1e2530;
    border-radius: 10px;
    padding: 16px 20px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s ease;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    opacity: 0;
    transition: opacity 0.2s;
}
.stat-card:hover { border-color: #2d3a4a; }
.stat-card:hover::before { opacity: 1; }
.stat-label {
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 6px;
}
.stat-value {
    font-family: 'DM Mono', monospace;
    font-size: 1.6rem;
    font-weight: 500;
    color: #f1f5f9;
    line-height: 1;
}
.stat-value.accent { color: #38bdf8; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: #0d1117;
    border: 1px solid #1e2530;
    border-radius: 8px;
    padding: 4px;
    margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    height: 36px;
    border-radius: 6px;
    padding: 0 16px;
    font-size: 0.8rem;
    font-weight: 500;
    color: #475569;
    background: transparent;
    border: none;
    transition: all 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: #94a3b8; background: #161b22; }
.stTabs [aria-selected="true"] {
    background: #161b22 !important;
    color: #f1f5f9 !important;
    border: 1px solid #1e2530 !important;
}

/* ── Section Headers ── */
.section-header {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    margin: 0 0 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e2530;
}

/* ── Buttons ── */
.stButton > button {
    background: #0d1117;
    color: #94a3b8;
    border: 1px solid #1e2530;
    border-radius: 7px;
    padding: 8px 18px;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.82rem;
    font-weight: 500;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background: #161b22;
    color: #f1f5f9;
    border-color: #38bdf8;
}
.stButton > button:active {
    background: rgba(56,189,248,0.1);
    border-color: #38bdf8;
    color: #38bdf8;
}

/* ── Select Box ── */
.stSelectbox > div > div {
    background: #0d1117;
    border-color: #1e2530 !important;
    border-radius: 7px;
    font-size: 0.85rem;
    color: #e2e8f0;
}
.stSelectbox > div > div:hover { border-color: #38bdf8 !important; }
[data-baseweb="popover"] { background: #0d1117 !important; border: 1px solid #1e2530 !important; }

/* ── Tables ── */
.stTable table {
    background: #0d1117;
    border-collapse: collapse;
    width: 100%;
    font-size: 0.82rem;
}
.stTable th {
    background: #111827;
    color: #475569;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 600;
    border-bottom: 1px solid #1e2530;
    padding: 10px 14px;
}
.stTable td {
    color: #94a3b8;
    border-bottom: 1px solid #111827;
    padding: 9px 14px;
}
.stTable tr:hover td { background: #0d1117; color: #e2e8f0; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #38bdf8 !important; }

/* ── Bar chart ── */
[data-testid="stVegaLiteChart"] { border-radius: 8px; overflow: hidden; }

/* ── Success / Warning / Error ── */
.stSuccess {
    background: rgba(34,197,94,0.08) !important;
    border: 1px solid rgba(34,197,94,0.2) !important;
    border-radius: 8px !important;
    color: #4ade80 !important;
    font-size: 0.82rem;
}
.stWarning {
    background: rgba(234,179,8,0.06) !important;
    border: 1px solid rgba(234,179,8,0.15) !important;
    border-radius: 8px !important;
    color: #facc15 !important;
    font-size: 0.82rem;
}
.stError {
    background: rgba(239,68,68,0.06) !important;
    border: 1px solid rgba(239,68,68,0.15) !important;
    border-radius: 8px !important;
    color: #f87171 !important;
    font-size: 0.82rem;
}

/* ── Image captions ── */
.stImage figcaption {
    font-size: 0.72rem;
    color: #334155;
    letter-spacing: 0.04em;
    text-align: center;
    margin-top: 6px;
}

/* ── Panel containers ── */
.panel {
    background: #0d1117;
    border: 1px solid #1e2530;
    border-radius: 10px;
    padding: 20px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0a0d14; }
::-webkit-scrollbar-thumb { background: #1e2530; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #2d3a4a; }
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

@st.cache_data
def load_recommender_data():
    """Load large transactional datasets for the recommendation engine."""
    order_products = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, 'order_products__prior.csv'))
    products = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, 'products.csv'))
    reorder_rates = order_products.groupby('product_id')['reordered'].mean().rename('reorder_rate')
    return order_products, products, reorder_rates

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<h1>Control Panel</h1>", unsafe_allow_html=True)

    st.markdown("**Edge Filter**")
    weight_thresh = st.slider(
        "Min Co-occurrence Weight",
        min_value=0, max_value=50, value=0,
        help="Remove edges with fewer co-occurrences than this threshold."
    )

    st.markdown("**Display**")
    top_n = st.slider(
        "Top-N Results",
        min_value=5, max_value=100, value=20,
        help="Number of items shown in rankings and charts."
    )

    st.divider()
    st.info("Using **Graph V3** (Association Rules) — statistically filtered for significance.")

# Load and filter graph
G_base = get_graph("V3")
G = filter_graph(G_base, weight_thresh)

# --- HELPER FUNCTIONS ---
def draw_pyvis(G_sub, height="580px"):
    net = Network(height=height, width="100%", bgcolor="#0a0d14", font_color="#94a3b8", notebook=False)

    for node, attrs in G_sub.nodes(data=True):
        label = attrs.get('product_name', str(node))
        color = attrs.get('color', '#38bdf8')
        title = f"<b>{label}</b><br><span style='color:#64748b'>ID: {node}</span>"
        if 'community' in attrs:
            title += f"<br>Community: {attrs['community']}"
        net.add_node(node, label=label, title=title, color=color, size=18,
                     font={"size": 11, "color": "#94a3b8"})

    for u, v, d in G_sub.edges(data=True):
        weight = d.get('weight', 1)
        net.add_edge(u, v, value=weight, title=f"Co-occurrence: {weight}",
                     color={"color": "#1e2d3d", "highlight": "#38bdf8"})

    net.toggle_physics(True)
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -55,
          "centralGravity": 0.01,
          "springLength": 110,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "stabilization": {
          "enabled": true,
          "iterations": 300,
          "updateInterval": 25,
          "fit": true
        }
      },
      "edges": { "smooth": { "type": "continuous" } },
      "interaction": { "hover": true, "tooltipDelay": 100 }
    }
    """)

    import uuid
    filename = os.path.join(current_dir, f"graph_{uuid.uuid4().hex}.html")
    net.save_graph(filename)

    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    # Inject dark background + disable physics once stabilization finishes
    stop_physics_script = """
    <script>
      document.addEventListener("DOMContentLoaded", function() {
        var checkNetwork = setInterval(function() {
          if (typeof network !== "undefined") {
            clearInterval(checkNetwork);
            network.once("stabilizationIterationsDone", function() {
              network.setOptions({ physics: { enabled: false } });
            });
          }
        }, 100);
      });
    </script>
    """
    content = content.replace(
        "<body>",
        '<body style="background:#0a0d14;margin:0;padding:0;">'
    )
    content = content.replace("</body>", stop_physics_script + "</body>")

    html.html(content, height=int(height[:-2]) + 30, scrolling=False)
    os.remove(filename)

# --- MAIN HEADER ---
st.markdown("""
<div class="page-header">
    <p class="page-title">Network Analytics</p>
    <span class="page-badge">Instacart · V3</span>
</div>
<p class="page-subtitle">Quantifying product associations and behavioral shopping patterns</p>
""", unsafe_allow_html=True)

# --- GLOBAL STAT CARDS ---
n_nodes = G.number_of_nodes()
n_edges = G.number_of_edges()
n_comps = nx.number_connected_components(G) if n_nodes > 0 else 0

# Largest Connected Component
if n_nodes > 0:
    LCC_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(LCC_nodes).copy()
else:
    G_lcc = G

lcc_nodes   = G_lcc.number_of_nodes()
lcc_edges   = G_lcc.number_of_edges()
lcc_density = nx.density(G_lcc)
lcc_pct     = (lcc_nodes / n_nodes * 100) if n_nodes > 0 else 0

try:
    lcc_avg_clustering = nx.average_clustering(G_lcc)
except Exception:
    lcc_avg_clustering = 0.0

if lcc_nodes <= 500:
    try:
        lcc_avg_path = nx.average_shortest_path_length(G_lcc)
        lcc_diameter = nx.diameter(G_lcc)
    except Exception:
        lcc_avg_path = None
        lcc_diameter = None
else:
    lcc_avg_path = None
    lcc_diameter = None

avg_path_str  = f"{lcc_avg_path:.3f}"  if lcc_avg_path  is not None else "N/A"
diameter_str  = str(lcc_diameter)      if lcc_diameter  is not None else "N/A"
skipped_note  = '<div style="font-size:0.68rem;color:#334155;margin-top:4px;">LCC &gt; 500 nodes</div>'
avg_path_note = "" if lcc_avg_path  is not None else skipped_note
diameter_note = "" if lcc_diameter  is not None else skipped_note

st.markdown(f"""
<div style="margin-bottom:0.5rem;">
  <span style="font-size:0.7rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:#475569;">
    Full Graph
  </span>
</div>
<div class="stat-row">
  <div class="stat-card">
    <div class="stat-label">Total Nodes</div>
    <div class="stat-value accent">{n_nodes:,}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Total Edges</div>
    <div class="stat-value accent">{n_edges:,}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Components</div>
    <div class="stat-value">{n_comps:,}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Overall Density</div>
    <div class="stat-value">{nx.density(G):.5f}</div>
  </div>
</div>

<div style="margin:1.25rem 0 0.5rem;">
  <span style="font-size:0.7rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:#475569;">
    Largest Connected Component (LCC)
  </span>
</div>
<div class="stat-row" style="grid-template-columns:repeat(6,1fr);">
  <div class="stat-card">
    <div class="stat-label">LCC Nodes</div>
    <div class="stat-value accent">{lcc_nodes:,}</div>
    <div style="font-size:0.7rem;color:#334155;margin-top:4px;">{lcc_pct:.1f}% of graph</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">LCC Edges</div>
    <div class="stat-value accent">{lcc_edges:,}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">LCC Density</div>
    <div class="stat-value">{lcc_density:.4f}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Avg Clustering</div>
    <div class="stat-value">{lcc_avg_clustering:.4f}</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">Avg Path Length</div>
    <div class="stat-value">{avg_path_str}</div>
    {avg_path_note}
  </div>
  <div class="stat-card">
    <div class="stat-label">Diameter</div>
    <div class="stat-value">{diameter_str}</div>
    {diameter_note}
  </div>
</div>
""", unsafe_allow_html=True)

# --- TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "  Network Overview  ",
    "  Centrality  ",
    "  Communities  ",
    "  Link Prediction  ",
    "  Product Recommender  ",
    "  Research Reports  ",
])

# ─────────────────────────────────────────────
# TAB 1 · OVERVIEW
# ─────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Interactive Product Network</div>', unsafe_allow_html=True)

    if G.number_of_nodes() > 0:
        G_viz = G
        if G.number_of_nodes() > 500:
            LCC_nodes = max(nx.connected_components(G), key=len)
            G_viz = G.subgraph(LCC_nodes).copy()
        draw_pyvis(G_viz)
    else:
        st.error("No nodes match the current filter. Try lowering the edge weight threshold.")

# ─────────────────────────────────────────────
# TAB 2 · CENTRALITY
# ─────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Centrality & Influence</div>', unsafe_allow_html=True)

    cent_measure = st.selectbox(
        "Centrality measure",
        ["Degree", "Betweenness", "Closeness", "Eigenvector"],
        label_visibility="collapsed"
    )

    if G.number_of_nodes() > 0:
        with st.spinner("Computing centrality…"):
            scores = calculate_centrality(G, cent_measure)

        top_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        df_cent = pd.DataFrame(top_scores, columns=["node_id", "score"])
        df_cent['Product'] = df_cent['node_id'].apply(
            lambda x: G.nodes[x].get('product_name', f"ID {x}")
        )

        col_chart, col_table, col_graph = st.columns([1.1, 0.8, 1.1], gap="large")

        with col_chart:
            st.markdown('<div class="section-header">Score Distribution</div>', unsafe_allow_html=True)
            st.bar_chart(
                df_cent.set_index('Product')['score'],
                color="#38bdf8",
                height=420
            )

        with col_table:
            st.markdown('<div class="section-header">Rankings</div>', unsafe_allow_html=True)
            df_display = df_cent[['Product', 'score']].copy()
            df_display.columns = ['Product', 'Score']
            df_display.index = range(1, len(df_display) + 1)
            df_display['Score'] = df_display['Score'].map(lambda x: f"{x:.4f}")
            # Add degree count as extra context
            df_display['Connections'] = df_cent['node_id'].apply(
                lambda x: G.degree(x)
            ).values
            st.dataframe(
                df_display,
                use_container_width=True,
                height=420,
                column_config={
                    "Product":     st.column_config.TextColumn("Product", width="large"),
                    "Score":       st.column_config.TextColumn("Score",   width="small"),
                    "Connections": st.column_config.NumberColumn("# Links", width="small"),
                }
            )

        with col_graph:
            st.markdown('<div class="section-header">Subgraph View</div>', unsafe_allow_html=True)
            G_cent = G.copy()
            norm = mcolors.Normalize(vmin=min(scores.values()), vmax=max(scores.values()))
            cmap = plt.get_cmap('cool')
            for node in G_cent.nodes():
                G_cent.nodes[node]['color'] = mcolors.to_hex(cmap(norm(scores.get(node, 0))))

            top_nodes = [n for n, _ in top_scores]
            neighbor_nodes = list({nb for n in top_nodes for nb in G.neighbors(n)})
            subgraph_nodes = list(set(top_nodes + neighbor_nodes))
            draw_pyvis(G_cent.subgraph(subgraph_nodes), height="420px")

# ─────────────────────────────────────────────
# TAB 3 · COMMUNITIES
# ─────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Louvain Community Detection</div>', unsafe_allow_html=True)

    if st.button("Run Louvain Partitioning"):
        if G.number_of_nodes() > 0:
            with st.spinner("Partitioning graph…"):
                partition, modularity = get_louvain_communities(G)

            n_communities = len(set(partition.values()))
            st.success(f"Found **{n_communities}** communities · Modularity **{modularity:.4f}**")

            nx.set_node_attributes(G, partition, 'community')
            colors = [
                "#38bdf8","#818cf8","#34d399","#fb923c",
                "#f472b6","#a78bfa","#facc15","#2dd4bf",
                "#f87171","#60a5fa","#4ade80","#e879f9"
            ]
            for node, cid in partition.items():
                G.nodes[node]['color'] = colors[cid % len(colors)]

            draw_pyvis(G)
        else:
            st.error("Graph is empty — adjust the filter settings.")

# ─────────────────────────────────────────────
# TAB 4 · LINK PREDICTION
# ─────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Predicted Associations</div>', unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#475569;font-size:0.85rem;margin-bottom:1rem;'>"
        "Adamic–Adar index prediction based on shared neighbourhood topology."
        "</p>",
        unsafe_allow_html=True
    )

    if st.button("Generate Predictions"):
        if G.number_of_nodes() > 1:
            with st.spinner("Running Adamic–Adar algorithm…"):
                preds = sorted(
                    list(nx.adamic_adar_index(G)),
                    key=lambda x: x[2], reverse=True
                )[:top_n]

            if preds:
                rows = [
                    {
                        "Product A": G.nodes[u].get('product_name', str(u)),
                        "Product B": G.nodes[v].get('product_name', str(v)),
                        "Score":     round(s, 4)
                    }
                    for u, v, s in preds
                ]
                df_pred = pd.DataFrame(rows)
                df_pred.index += 1  # 1-based rank
                st.table(df_pred)
            else:
                st.warning("No high-probability links found with the current graph topology.")
        else:
            st.warning("Not enough nodes to compute predictions.")

# ─────────────────────────────────────────────
# TAB 5 · RECOMMENDER
# ─────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Cross-Selling Recommender</div>', unsafe_allow_html=True)
    
    # Load required data
    with st.spinner("Loading transactional history (this may take a moment)..."):
        df_orders, df_prod, ser_reorder = load_recommender_data()
    
    # Identify Isolated vs LCC nodes
    all_pids = set(G_base.nodes())
    lcc_pids = set(G_lcc.nodes())
    isolated_pids = all_pids - lcc_pids
    
    col_input, col_config = st.columns([2, 1], gap="large")
    
    with col_input:
        st.markdown("**1. Select Target Product**")
        # Searchable list of ALL products
        prod_options = {row['product_id']: row['product_name'] for _, row in df_prod.iterrows()}
        target_pid = st.selectbox(
            "Search for a product...",
            options=list(prod_options.keys()),
            format_func=lambda x: f"{prod_options[x]} (ID: {x})",
            label_visibility="collapsed"
        )
        
        is_isolated = target_pid in isolated_pids
        status_color = "#f87171" if is_isolated else "#4ade80"
        status_text = "Isolated (Outside LCC)" if is_isolated else "Connected (In LCC)"
        st.markdown(f"""
        <div style="background:rgba(30,41,59,0.5); padding:12px; border-radius:8px; border-left:4px solid {status_color};">
            <span style="color:#94a3b8; font-size:0.8rem;">Status:</span> 
            <span style="color:{status_color}; font-weight:600; font-size:0.9rem;">{status_text}</span>
        </div>
        """, unsafe_allow_html=True)

    with col_config:
        st.markdown("**2. Strategy**")
        strategy = st.radio(
            "Recommendation Engine",
            ["Approach A: Metadata", "Approach B: Co-occurrence", "Approach C: Hybrid"],
            label_visibility="collapsed"
        )
        if strategy.startswith("Approach C"):
            alpha = st.slider("Alpha (Co-occurrence Weight)", 0.0, 1.0, 0.6)
        else:
            alpha = 0.6

    if st.button("Generate Recommendations", key="gen_recs"):
        with st.spinner("Analyzing shopping patterns..."):
            if strategy.startswith("Approach A"):
                recs = utils.recommend_approach_A(target_pid, G_lcc, df_prod, top_k=top_n)
            elif strategy.startswith("Approach B"):
                recs = utils.recommend_approach_B(target_pid, df_orders, lcc_pids, top_k=top_n)
            else:
                recs = utils.recommend_approach_C(target_pid, df_orders, lcc_pids, ser_reorder, top_k=top_n, alpha=alpha)
        
        if not recs:
            st.warning("No recommendations found. This product might have very limited purchase history.")
        else:
            # Display results
            st.markdown(f'<div class="section-header">Top {len(recs)} Recommendations for "{prod_options[target_pid]}"</div>', unsafe_allow_html=True)
            
            recs_data = []
            for pid in recs:
                meta = df_prod[df_prod['product_id'] == pid].iloc[0]
                recs_data.append({
                    "Product": meta['product_name'],
                    "Aisle": df_orders.merge(pd.read_csv(os.path.join(utils.RAW_DATA_DIR, 'aisles.csv')), on='aisle_id').iloc[0]['aisle'] if False else "View in Table", # Placeholder, let's just use meta
                    "ID": pid,
                    "Reorder Rate": f"{ser_reorder.get(pid, 0):.2%}"
                })
            
            # Since df_prod doesn't have aisle names (just IDs), we should join them
            aisles = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, 'aisles.csv'))
            depts = pd.read_csv(os.path.join(utils.RAW_DATA_DIR, 'departments.csv'))
            df_display_recs = pd.DataFrame([
                {
                    "Rank": i+1,
                    "Product": prod_options[pid],
                    "Aisle": aisles[aisles['aisle_id'] == df_prod[df_prod['product_id'] == pid]['aisle_id'].values[0]]['aisle'].values[0],
                    "Department": depts[depts['department_id'] == df_prod[df_prod['product_id'] == pid]['department_id'].values[0]]['department'].values[0],
                    "Reorder Rate": f"{ser_reorder.get(pid, 0):.2%}"
                }
                for i, pid in enumerate(recs)
            ])
            
            st.dataframe(
                df_display_recs,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", width="small"),
                    "Product": st.column_config.TextColumn("Recommended Product", width="large"),
                }
            )

# ─────────────────────────────────────────────
# TAB 6 · RESEARCH REPORTS
# ─────────────────────────────────────────────
with tab6:
    st.markdown('<div class="section-header">Static Research Outputs</div>', unsafe_allow_html=True)

    img_files = [
        ("v3_comparison_with_legends.png",     "Multi-Metric Centrality Comparison"),
        ("link_pred_roc_curves.png",            "Link Prediction ROC Curves"),
        ("v3_communities_network.png",          "Louvain Community Network"),
        ("v3_network_dept_map_improved.png",    "Departmental Alignment Map"),
        ("degree_dist.png",                     "Network Degree Distribution"),
        ("v3_community_size_dist.png",          "Community Size Distribution"),
    ]

    cols = st.columns(2, gap="medium")
    for i, (filename, caption) in enumerate(img_files):
        img_path = os.path.join(FIGURES_DIR, filename)
        if os.path.exists(img_path):
            with cols[i % 2]:
                st.image(img_path, caption=caption, use_container_width=True)
        else:
            with cols[i % 2]:
                st.warning(f"`{filename}` not found in `outputs/figures/`")