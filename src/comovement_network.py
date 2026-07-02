# CPI Item-Level Price Co-Movement Network  
import os, pickle, warnings
from collections import Counter
from math import log2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from community import community_louvain

warnings.filterwarnings("ignore")

INPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "Price_Change_Vectors_and_Categories.xlsx")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
TAU = 0.5
K   = 3
VECTOR_COLS = ['ΔP_M2','ΔP_M3','ΔP_M4','ΔP_M5','ΔP_M6','ΔP_M7','ΔP_M8','ΔP_M9','ΔP_M10','ΔP_M11','ΔP_M12']
YEARS = [2023, 2024, 2025]

CATEGORY_COLORS = {'Food':'#e74c3c','Tobacco':'#8e44ad','Fuel & Lighting':'#f39c12','Household & Personal Care':'#27ae60',
'Clothing & Footwear':'#2980b9','Transport':'#16a085','Services & Misc':'#7f8c8d',}

#we loaded the data first
print("=" * 60)
print("BLOCK 1  —  Loading data")
print("=" * 60)
df = pd.read_excel(INPUT_FILE)
items       = sorted(df['ITEM'].unique())
item_to_idx = {item: idx for idx, item in enumerate(items)}
idx_to_item = {idx: item  for item, idx  in item_to_idx.items()}
category_map = (df[['ITEM','CATEGORY']].drop_duplicates().set_index('ITEM')['CATEGORY'].to_dict())
cities   = sorted(df['CITY'].unique())
n_items  = len(items)
n_cities = len(cities)

print(f"  Items   : {n_items}")
print(f"  Cities  : {n_cities}")
print(f"  Years   : {YEARS}")
#printed the  vector lengths per item 
print(f"\n  Vector length per item (number of monthly price changes) : {len(VECTOR_COLS)}")
year_dfs = {y: df[df['YEAR'] == y].copy() for y in YEARS}
sample_year = 2023
sample_df   = year_dfs[sample_year]
print(f"\n  Sample vector lengths  —  Year {sample_year}  (first 10 items):")
print(f"  {'Item':<45} {'Vector Length':>14}")
print(f"  {'-'*61}")
for item in items[:10]:
    item_rows = sample_df[sample_df['ITEM'] == item]
    vlen = len(VECTOR_COLS)
    non_null = item_rows[VECTOR_COLS].notna().sum(axis=1).max() if len(item_rows) > 0 else 0
    print(f"  {item:<45} {non_null:>14}")
print(f"  ... (all {n_items} items have vectors of length {len(VECTOR_COLS)})")

#COSINE SIMILARITY
print("\n" + "=" * 60)
print("BLOCK 2  —  Computing cosine similarities")
print("=" * 60)

def cosine_similarity(v1, v2):
    dot = 0.0
    for k in range(len(v1)):
        dot += v1[k] * v2[k]
    mag1 = sum(x * x for x in v1) ** 0.5
    mag2 = sum(x * x for x in v2) ** 0.5
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)
sim = {y: {c: np.zeros((n_items, n_items)) for c in cities} for y in YEARS}#n_items × n_items numpy matrix
for year in YEARS:
    ydf = year_dfs[year]
    for city in cities:
        cdf = ydf[ydf['CITY'] == city].set_index('ITEM')
        for i_idx, item_i in enumerate(items):
            for j_idx, item_j in enumerate(items):
                if j_idx <= i_idx:
                    continue
                if item_i in cdf.index and item_j in cdf.index:
                    vi = cdf.loc[item_i, VECTOR_COLS].values.astype(float)
                    vj = cdf.loc[item_j, VECTOR_COLS].values.astype(float)
                    s  = cosine_similarity(vi, vj)
                else:
                    s  = 0.0
                sim[year][city][i_idx][j_idx] = s
                sim[year][city][j_idx][i_idx] = s
    print(f"  Year {year}  —  similarities computed across {n_cities} cities")


# the aggregat acroos cities
print("\n" + "=" * 60)
print("BLOCK 3  —  Aggregating across cities")
print("=" * 60)
N_y     = {y: np.zeros((n_items, n_items)) for y in YEARS}
avg_sim = {y: np.zeros((n_items, n_items)) for y in YEARS}
for year in YEARS:
    for i in range(n_items):
        for j in range(n_items):
            city_count = 0
            sim_total  = 0.0
            for city in cities:
                s = sim[year][city][i][j]
                if s >= TAU:
                    city_count += 1
                sim_total += s
            N_y[year][i][j]     = city_count
            avg_sim[year][i][j] = sim_total / n_cities
    print(f"  Year {year}  —  max cities agreeing on a pair: {int(N_y[year].max())}")

#GRAPHS
print("\n" + "=" * 60)
print("BLOCK 4  —  Building graphs")
print("=" * 60)
graphs = {} #year nd scheme
for year in YEARS:
    for scheme in ('unweighted', 'wt_city', 'wt_avg'):
        G = nx.Graph()
        for idx, item in idx_to_item.items():
            G.add_node(idx, name=item, category=category_map[item])
        for i in range(n_items):
            for j in range(i + 1, n_items):
                if N_y[year][i][j] >= K:
                    if scheme == 'unweighted':
                        G.add_edge(i, j)
                    elif scheme == 'wt_city':
                        G.add_edge(i, j, weight=float(N_y[year][i][j]))
                    elif scheme == 'wt_avg':
                        G.add_edge(i, j, weight=float(avg_sim[year][i][j]))
        graphs[(year, scheme)] = G
        print(f"  {year} | {scheme:12s}  nodes={G.number_of_nodes()}  "
              f"edges={G.number_of_edges()}")
#CENTRALITY
print("\n" + "=" * 60)
print("BLOCK 5  —  Computing centrality")
print("=" * 60)
rows = []
for (year, scheme), G in graphs.items():
    deg  = nx.degree_centrality(G)
    clos = nx.closeness_centrality(G)
    betw = nx.betweenness_centrality(G, normalized=True)
    wdeg = {}
    for node in G.nodes():
        wdeg[node] = round(sum(G[node][nb].get('weight', 0.0)
                               for nb in G.neighbors(node)), 4)
    for node in G.nodes():
        rows.append({'year':year,'scheme':scheme,'item_id':node,'item_name':idx_to_item[node],'category':category_map[idx_to_item[node]],
'degree_centrality':round(deg[node],  4),'closeness_centrality':round(clos[node], 4),'betweenness_centrality': round(betw[node], 4),'weighted_degree':wdeg[node],
        })
    print(f"  {year} | {scheme:12s}  centrality computed")

centrality_df = pd.DataFrame(rows)
uw_df = centrality_df[centrality_df['scheme'] == 'unweighted']
#CENTRALITY TABLES
def print_top5(df, metric, label):
    print(f"\n  {'Item':<42} {metric.replace('_',' ').title():>10}  Category")
    print(f"  {'-'*75}")
    sub = df.sort_values(metric, ascending=False).head(5)
    for rank, (_, r) in enumerate(sub.iterrows(), 1):
        print(f"  {rank}. {r['item_name']:<40} {r[metric]:>10.4f}  {r['category']}")

#Top5 across all years (unweighted)
print("\n" + "=" * 60)
print("TOP-5 BY DEGREE CENTRALITY  (all years, unweighted)")
print("=" * 60)
print_top5(uw_df, 'degree_centrality', 'Degree')
print("\n" + "=" * 60)
print("TOP-5 BY CLOSENESS CENTRALITY  (all years, unweighted)")
print("=" * 60)
print_top5(uw_df, 'closeness_centrality', 'Closeness')
print("\n" + "=" * 60)
print("TOP-5 BY BETWEENNESS CENTRALITY  (all years, unweighted)")
print("=" * 60)
print_top5(uw_df, 'betweenness_centrality', 'Betweenness')
#Top5 by degree per year 
print("\n" + "=" * 60)
print("TOP-5 BY DEGREE CENTRALITY  —  PER YEAR")
print("=" * 60)
for year in YEARS:
    sub = uw_df[uw_df['year'] == year]
    print(f"\n  Year {year}:")
    print(f"  {'Rank':<6} {'Item':<42} {'Degree':>8} {'Closeness':>11} {'Betweenness':>13}  Category")
    print(f"  {'-'*90}")
    for rank, (_, r) in enumerate(
            sub.sort_values('degree_centrality', ascending=False).head(5).iterrows(), 1):
        print(f"  {rank:<6} {r['item_name']:<42} "
              f"{r['degree_centrality']:>8.4f} "
              f"{r['closeness_centrality']:>11.4f} "
              f"{r['betweenness_centrality']:>13.5f}  {r['category']}")
#TEMPORAL ANALYSIS
print("\n" + "=" * 60)
print("TEMPORAL ANALYSIS")
print("=" * 60)
edge_sets = {}
for yr in YEARS:
    G = graphs[(yr, 'unweighted')]
    edge_sets[yr] = set(tuple(sorted(e)) for e in G.edges())
print(f"\n  {'Transition':<12} {'Total Edges':>12} {'Persistent':>11} "
      f"{'Appeared':>10} {'Disappeared':>13}")
print(f"  {'-'*62}")
temporal_stats = {}
for i in range(len(YEARS) - 1):
    ya, yb      = YEARS[i], YEARS[i + 1]
    persistent  = edge_sets[ya] & edge_sets[yb]
    appeared    = edge_sets[yb] - edge_sets[ya]
    disappeared = edge_sets[ya] - edge_sets[yb]
    temporal_stats[(ya, yb)] = dict(
        persistent=len(persistent),
        appeared=len(appeared),
        disappeared=len(disappeared)
    )
    total_b = len(edge_sets[yb])
    print(f"  {ya} -> {yb}   {total_b:>12}  {len(persistent):>11}  "
          f"{len(appeared):>9}  {len(disappeared):>12}")

top10_per_year = {}
for yr in YEARS:
    sub = uw_df[uw_df['year'] == yr].sort_values('degree_centrality', ascending=False)
    top10_per_year[yr] = set(sub.head(10)['item_name'].tolist())

stable_all   = top10_per_year[2023] & top10_per_year[2024] & top10_per_year[2025]
stable_23_24 = top10_per_year[2023] & top10_per_year[2024]
stable_24_25 = top10_per_year[2024] & top10_per_year[2025]

print(f"\n  Items stable in top-10 (2023 & 2024)  : {len(stable_23_24)}")
print(f"  Items stable in top-10 (2024 & 2025)  : {len(stable_24_25)}")
print(f"  Items stable in top-10 (all 3 years)  : {len(stable_all)}")
if stable_all:
    print("  Consistently central items:")
    for name in sorted(stable_all):
        print(f"    - {name}")

print(f"\n  Connected Components:")
print(f"  {'Year':<6} {'Components':>12} {'Largest CC':>12} {'Isolated':>10} {'Edges':>8}")
print(f"  {'-'*52}")
for yr in YEARS:
    G   = graphs[(yr, 'unweighted')]
    ccs = sorted(nx.connected_components(G), key=len, reverse=True)
    iso = sum(1 for c in ccs if len(c) == 1)
    print(f"  {yr:<6} {len(ccs):>12} {len(ccs[0]):>12} {iso:>10} {G.number_of_edges():>8}")
#CATEGORY ANALYSIS
print("\n" + "=" * 60)
print("CATEGORY ANALYSIS")
print("=" * 60)
def category_density(G):
    cat_items = {}
    for node in G.nodes():
        cat = G.nodes[node]['category']
        cat_items.setdefault(cat, []).append(node)
    within  = {}
    between = {}
    for cat, members in cat_items.items():
        n     = len(members)
        count = sum(1 for i in range(n) for j in range(i+1, n)
                    if G.has_edge(members[i], members[j]))
        max_e = n * (n - 1) / 2
        within[cat] = count / max_e if max_e > 0 else 0.0

    cats = sorted(cat_items.keys())
    for ci, ca in enumerate(cats):
        for cb in cats[ci+1:]:
            count = sum(1 for a in cat_items[ca] for b in cat_items[cb]
                        if G.has_edge(a, b))
            max_e = len(cat_items[ca]) * len(cat_items[cb])
            between[(ca, cb)] = count / max_e if max_e > 0 else 0.0
    return within, between

for yr in YEARS:
    G = graphs[(yr, 'unweighted')]
    wd, bd = category_density(G)
    print(f"\n  Year {yr}  —  Within-Category Edge Density:")
    print(f"  {'Category':<32} {'Density':>8}  {'Bar'}")
    print(f"  {'-'*55}")
    for cat, d in sorted(wd.items(), key=lambda x: -x[1]):
        bar = '#' * int(d * 20)
        print(f"  {cat:<32} {d:>8.3f}  {bar}")
    top3 = sorted(bd.items(), key=lambda x: -x[1])[:3]
    if top3:
        print(f"  Top-3 between-category pairs:")
        for (ca, cb), d in top3:
            print(f"    {ca}  <-->  {cb}  :  {d:.3f}")
# SENSITIVITY ANALYSIS
def quick_graph(year, tau, k_val):
    G = nx.Graph()
    G.add_nodes_from(range(n_items))
    for i in range(n_items):
        for j in range(i + 1, n_items):
            count = sum(1 for city in cities
                        if sim[year][city][i][j] >= tau)
            if count >= k_val:
                G.add_edge(i, j)
    return G
print("\n" + "=" * 60)
print("SENSITIVITY ANALYSIS")
print("=" * 60)
# Vary TAU  (K fixed)
TAU_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9]
print(f"\n  Varying TAU  (K = {K} fixed)  —  Year 2023:")
print(f"  {'TAU':<8} {'Edges':>8} {'Components':>12} {'Largest CC':>12}")
print(f"  {'-'*44}")
for tau_val in TAU_VALUES:
    G   = quick_graph(2023, tau_val, K)
    ccs = list(nx.connected_components(G))
    print(f"  {tau_val:<8} {G.number_of_edges():>8} "
          f"{len(ccs):>12} {max(len(c) for c in ccs):>12}")
# Vary K  (TAU fixed)
K_VALUES = [3, 5, 7, 9, 11]
print(f"\n  Varying K  (TAU = {TAU} fixed)  —  Year 2023:")
print(f"  {'K':<8} {'Edges':>8} {'Components':>12} {'Largest CC':>12}")
print(f"  {'-'*44}")
for k_val in K_VALUES:
    G   = quick_graph(2023, TAU, k_val)
    ccs = list(nx.connected_components(G))
    print(f"  {k_val:<8} {G.number_of_edges():>8} "
          f"{len(ccs):>12} {max(len(c) for c in ccs):>12}")
#ts da helper to draw one graph panel
def draw_panel(G, title, ax, use_weights=False):
    if G.number_of_nodes() == 0:
        ax.set_title(title); ax.axis('off'); return
    #for da circular layout 
    pos    = nx.circular_layout(G)
    colors = [CATEGORY_COLORS.get(G.nodes[n].get('category',''), '#bdc3c7')
              for n in G.nodes()]
    labels = {n: idx_to_item.get(n, str(n))[:8] for n in G.nodes()}
    if use_weights and nx.get_edge_attributes(G, 'weight'):
        wts   = [G[u][v].get('weight', 1) for u, v in G.edges()]
        max_w = max(wts) if wts else 1
        widths = [0.5 + 3.5 * (w / max_w) for w in wts]
        alphas = [0.2 + 0.6 * (w / max_w) for w in wts]
    else:
        widths = 0.7
        alphas = 0.3
    nx.draw_networkx_nodes(G, pos, node_color=colors,
                           node_size=160, ax=ax, alpha=0.9)
    nx.draw_networkx_labels(G, pos, labels=labels,
                            font_size=5, ax=ax, font_color='#222')
    if isinstance(widths, list):
        for (u, v), w, a in zip(G.edges(), widths, alphas):
            nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                                   width=w, alpha=a, ax=ax, edge_color='#555')
    else:
        nx.draw_networkx_edges(G, pos, width=widths,
                               alpha=alphas, ax=ax, edge_color='#555')

    present = set(G.nodes[n].get('category','') for n in G.nodes())
    patches = [mpatches.Patch(color=CATEGORY_COLORS[c], label=c)
               for c in CATEGORY_COLORS if c in present]
    ax.legend(handles=patches, fontsize=5, loc='upper left',
              framealpha=0.7, borderpad=0.3)
    ax.set_title(title, fontsize=8)
    ax.axis('off')
# Unweighted graphs
print("\n" + "=" * 60)
print("Generating figures...")
print("=" * 60)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(f"Item Co-Movement Network  —  Unweighted  (τ={TAU}, K={K})",
             fontsize=12, fontweight='bold')
for ax, yr in zip(axes, YEARS):
    G = graphs[(yr, 'unweighted')]
    draw_panel(G, f"{yr}  |  {G.number_of_edges()} edges", ax, use_weights=False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig1_unweighted.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig1_unweighted.png")

# FIG 2,Weighted (avg cosine similarity) graphs
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(f"Item Co-Movement Network  —  Weighted (avg cosine similarity)  (τ={TAU}, K={K})",
             fontsize=12, fontweight='bold')
for ax, yr in zip(axes, YEARS):
    G = graphs[(yr, 'wt_avg')]
    draw_panel(G, f"{yr}  |  thicker = more similar", ax, use_weights=True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig2_weighted.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig2_weighted.png")
# FIG 3 Centrality bar charts  (top-15, all 3 metrics, all 3 years)
fig, axes = plt.subplots(3, 3, figsize=(20, 16))
fig.suptitle("Centrality Measures  —  Top-15 Items per Year",
             fontsize=13, fontweight='bold')

metrics = [
    ('degree_centrality',      'Degree Centrality'),
    ('closeness_centrality',   'Closeness Centrality'),
    ('betweenness_centrality', 'Betweenness Centrality'),
]

for row, (metric, metric_label) in enumerate(metrics):
    for col, yr in enumerate(YEARS):
        ax  = axes[row, col]
        sub = (uw_df[uw_df['year'] == yr]
               .sort_values(metric, ascending=False)
               .head(15))
        colors = [CATEGORY_COLORS.get(c, '#bdc3c7') for c in sub['category']]
        ax.barh(range(len(sub)), sub[metric].values,
                color=colors, edgecolor='white', linewidth=0.4)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([n[:28] for n in sub['item_name']], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(metric_label, fontsize=8)
        ax.set_title(f"{metric_label}  —  {yr}", fontsize=9, fontweight='bold')
        ax.spines[['top','right']].set_visible(False)
patches = [mpatches.Patch(color=c, label=cat) for cat, c in CATEGORY_COLORS.items()]
fig.legend(handles=patches, loc='lower center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig(os.path.join(OUTPUT_DIR, "fig3_centrality.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig3_centrality.png")
# FIG 4 Sensitivity (TAU and K)
TAU_VALUES_PLOT = [0.5, 0.6, 0.7, 0.8, 0.9]
K_VALUES_PLOT   = [3, 5, 7, 9, 11]
tau_edges = {yr: [] for yr in YEARS}
tau_comps = {yr: [] for yr in YEARS}
k_edges   = {yr: [] for yr in YEARS}
k_comps   = {yr: [] for yr in YEARS}
for yr in YEARS:
    for tau_val in TAU_VALUES_PLOT:
        G   = quick_graph(yr, tau_val, K)
        ccs = list(nx.connected_components(G))
        tau_edges[yr].append(G.number_of_edges())
        tau_comps[yr].append(len(ccs))
    for k_val in K_VALUES_PLOT:
        G   = quick_graph(yr, TAU, k_val)
        ccs = list(nx.connected_components(G))
        k_edges[yr].append(G.number_of_edges())
        k_comps[yr].append(len(ccs))
yr_colors = ['#3498db', '#e67e22', '#2ecc71']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Sensitivity Analysis  —  Effect of τ and K on Graph Structure",
             fontsize=12, fontweight='bold')
# TAU vs edges
ax = axes[0, 0]
for yr, col in zip(YEARS, yr_colors):
    ax.plot(TAU_VALUES_PLOT, tau_edges[yr], marker='o', color=col,
            linewidth=2, label=str(yr))
    for t, e in zip(TAU_VALUES_PLOT, tau_edges[yr]):
        ax.annotate(str(e), (t, e), textcoords='offset points',
                    xytext=(0, 6), ha='center', fontsize=7, color=col)
ax.set_title(f'Edges vs TAU  (K={K} fixed)', fontsize=10)
ax.set_xlabel('TAU'); ax.set_ylabel('Number of Edges')
ax.legend(title='Year'); ax.spines[['top','right']].set_visible(False)
# TAU vs components
ax = axes[0, 1]
for yr, col in zip(YEARS, yr_colors):
    ax.plot(TAU_VALUES_PLOT, tau_comps[yr], marker='s', color=col,
            linewidth=2, label=str(yr))
ax.set_title(f'Components vs TAU  (K={K} fixed)', fontsize=10)
ax.set_xlabel('TAU'); ax.set_ylabel('Connected Components')
ax.legend(title='Year'); ax.spines[['top','right']].set_visible(False)
# K vs edges
ax = axes[1, 0]
for yr, col in zip(YEARS, yr_colors):
    ax.plot(K_VALUES_PLOT, k_edges[yr], marker='o', color=col,
            linewidth=2, label=str(yr))
    for k_v, e in zip(K_VALUES_PLOT, k_edges[yr]):
        ax.annotate(str(e), (k_v, e), textcoords='offset points',
                    xytext=(0, 6), ha='center', fontsize=7, color=col)
ax.set_title(f'Edges vs K  (TAU={TAU} fixed)', fontsize=10)
ax.set_xlabel('K'); ax.set_ylabel('Number of Edges')
ax.legend(title='Year'); ax.spines[['top','right']].set_visible(False)
# K vs components
ax = axes[1, 1]
for yr, col in zip(YEARS, yr_colors):
    ax.plot(K_VALUES_PLOT, k_comps[yr], marker='s', color=col,
            linewidth=2, label=str(yr))
ax.set_title(f'Components vs K  (TAU={TAU} fixed)', fontsize=10)
ax.set_xlabel('K'); ax.set_ylabel('Connected Components')
ax.legend(title='Year'); ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig4_sensitivity.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig4_sensitivity.png")
# FIG 5 Temporal analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Temporal Edge Analysis  (Unweighted Graph)", fontsize=12, fontweight='bold')
#bar chart for examp persistent / appeared / disappeared
ax = axes[0]
transitions = [(2023, 2024), (2024, 2025)]
x     = np.arange(len(transitions))
width = 0.25
ax.bar(x - width, [temporal_stats[t]['persistent']  for t in transitions],
       width, label='Persistent',   color='#2ecc71', edgecolor='white')
ax.bar(x,         [temporal_stats[t]['appeared']    for t in transitions],
       width, label='Appeared',     color='#3498db', edgecolor='white')
ax.bar(x + width, [temporal_stats[t]['disappeared'] for t in transitions],
       width, label='Disappeared',  color='#e74c3c', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(['2023 -> 2024', '2024 -> 2025'])
ax.set_ylabel('Number of Edges')
ax.set_title('Edge Transitions Between Years')
ax.legend()
ax.spines[['top','right']].set_visible(False)
#line chart for total edges per year
ax = axes[1]
for scheme, label, col in [
    ('unweighted', 'Unweighted',        '#2c3e50'),
    ('wt_city',    'Weighted (City)',   '#e67e22'),
    ('wt_avg',     'Weighted (Avg Sim)','#8e44ad'),
]:
    counts = [graphs[(yr, scheme)].number_of_edges() for yr in YEARS]
    ax.plot(YEARS, counts, marker='o', linewidth=2, color=col, label=label)
    for yr, cnt in zip(YEARS, counts):
        ax.annotate(str(cnt), (yr, cnt), textcoords='offset points',
                    xytext=(0, 8), ha='center', fontsize=8, color=col)
ax.set_xticks(YEARS)
ax.set_ylabel('Number of Edges')
ax.set_title('Total Edges per Year — All Schemes')
ax.legend()
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig5_temporal.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig5_temporal.png")

# FIG 6,Category analysis
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Category Connectivity  —  Edge Density Heatmap per Year",
             fontsize=12, fontweight='bold')
CATS = sorted(set(category_map.values()))
for ax, yr in zip(axes, YEARS):
    G       = graphs[(yr, 'unweighted')]
    wd, bd  = category_density(G)
    n   = len(CATS)
    mat = np.zeros((n, n))
    for k_a, ca in enumerate(CATS):
        for k_b, cb in enumerate(CATS):
            if ca == cb:
                mat[k_a, k_b] = wd.get(ca, 0)
            else:
                key = tuple(sorted([ca, cb]))
                mat[k_a, k_b] = bd.get(key, 0)
    short = [c.replace(' & ','\n& ').replace(' Personal','\nPersonal') for c in CATS]
    sns.heatmap(mat, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=short, yticklabels=short,
                ax=ax, linewidths=0.3, vmin=0, vmax=1,
                cbar_kws={'shrink': 0.8})
    ax.set_title(f'Year {yr}', fontsize=10)
    ax.tick_params(axis='x', rotation=40, labelsize=6)
    ax.tick_params(axis='y', rotation=0,  labelsize=6)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig6_category.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig6_category.png")
print("\n" + "=" * 60)
print("DONE  —  6 figures saved:")
for fig_name in ["fig1_unweighted.png", "fig2_weighted.png","fig3_centrality.png", "fig4_sensitivity.png",
"fig5_temporal.png",   "fig6_category.png"]:
    path = os.path.join(OUTPUT_DIR, fig_name)
    exists = "OK" if os.path.exists(path) else "MISSING"
    print(f"  [{exists}]  {fig_name}")
print("=" * 60)

