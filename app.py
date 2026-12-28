from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# 1. Page config & dark SaaS header
st.set_page_config(page_title="Customer Segmentation Engine", page_icon="🧬", layout="wide")

st.markdown("""
<style>
    .hero-box {
        background: linear-gradient(135deg, #1E293B 0%, #0F766E 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        border: 1px solid rgba(45, 212, 191, 0.35);
        margin-bottom: 1.5rem;
    }
    .hero-title { font-size: 2rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { color: #CBD5E1; font-size: 1rem; margin-top: 0.4rem; }
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid rgba(148, 163, 184, 0.15);
        padding: 1rem 1.2rem;
        border-radius: 12px;
    }
        div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
        color: #94A3B8 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }

</style>
<div class="hero-box">
    <p class="hero-title">🧬 Customer Segmentation & Persona Intelligence</p>
    <p class="hero-sub">Unsupervised K-Means clustering + 3D PCA explorer — test where any new shopper lands in real time.</p>
</div>
""", unsafe_allow_html=True)

# 2. Load saved artifacts & pre-clustered dataset
@st.cache_resource
def load_assets():
    base_dir = Path(__file__).parent
    artifacts = joblib.load(base_dir / "segmentation_model.joblib")
    df = pd.read_csv(base_dir / "segmented_customers.csv")
    return artifacts, df

artifacts, df = load_assets()
pipeline = artifacts["pipeline"]
pca = artifacts["pca"]
features = artifacts["features"]

# 3. Assign human-readable business personas based on each cluster's average income & spending
summary = df.groupby("Cluster")[features].mean()
persona_map = {}
strategy_map = {}

for cid, row in summary.iterrows():
    inc, spend, age = row["AnnualIncome"], row["SpendingScore"], row["Age"]
    if inc >= 70 and spend >= 60:
        persona_map[cid] = "💎 VIP High-Spend Loyalists"
        strategy_map[cid] = "Offer early access to luxury launches, VIP concierge perks, and exclusive loyalty rewards."
    elif inc >= 70 and spend < 40:
        persona_map[cid] = "💼 Affluent Careful Savers"
        strategy_map[cid] = "Highlight product durability, ROI/value bundles, and targeted high-ticket promotions."
    elif inc < 45 and spend >= 60:
        persona_map[cid] = "⚡ Young Trend & Impulse Buyers"
        strategy_map[cid] = "Target with flash sales, social media drops, BNPL (Buy Now Pay Later), and student/trend discounts."
    elif inc < 45 and spend < 40:
        persona_map[cid] = "🪙 Budget-Conscious Shoppers"
        strategy_map[cid] = "Send essential value packs, clearance coupons, and free-shipping thresholds."
    else:
        persona_map[cid] = "⚖️ Steady Core Middle-Market"
        strategy_map[cid] = "Maintain engagement with seasonal newsletters, bundle deals, and cross-sell recommendations."

df["Persona"] = df["Cluster"].map(persona_map)

# 4. Sidebar: Predict cluster for a brand-new customer
st.sidebar.header("🎛️ Test a New Shopper")
age = st.sidebar.slider("Age", min_value=18, max_value=70, value=30)
income = st.sidebar.slider("Annual Income (k$)", min_value=15, max_value=140, value=75)
spending = st.sidebar.slider("Spending Score (1–100)", min_value=1, max_value=100, value=80)

new_customer = pd.DataFrame([{"Age": age, "AnnualIncome": income, "SpendingScore": spending}])

# Predict cluster & project new customer onto the exact same 3D PCA space
pred_cluster = int(pipeline.predict(new_customer)[0])
new_scaled = pipeline.named_steps["scaler"].transform(new_customer)
new_pca = pca.transform(new_scaled)[0]
pred_persona = persona_map[pred_cluster]

# 5. Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Assigned Cluster", f"Cluster {pred_cluster}")
k2.metric("Customer Persona", pred_persona.split(" ", 1)[1])
k3.metric("Annual Income", f"${income}k")
k4.metric("Spending Score", f"{spending} / 100")

st.markdown("---")

# 6. Main Visuals: 3D PCA Cluster Galaxy + Persona Strategy
col1, col2 = st.columns([1.4, 1])

with col1:
    st.subheader("🌌 Interactive 3D PCA Cluster Map")
    fig = px.scatter_3d(
        df,
        x="PCA1",
        y="PCA2",
        z="PCA3",
        color="Persona",
        hover_data=["Age", "AnnualIncome", "SpendingScore"],
        opacity=0.82,
        height=480
    )
    # Add a bright gold diamond marker showing where the sidebar's new shopper lands!
    fig.add_trace(go.Scatter3d(
        x=[new_pca[0]],
        y=[new_pca[1]],
        z=[new_pca[2]],
        mode="markers+text",
        marker=dict(size=12, color="#FACC15", symbol="diamond", line=dict(color="white", width=2)),
        name="⭐ New Shopper (You)",
        text=["New Shopper"],
        textposition="top center"
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15)
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🎯 Marketing & Retention Playbook")
    st.success(f"**Matched Segment:** {pred_persona}")
    st.info(f"**Recommended Strategy:**\n\n{strategy_map[pred_cluster]}")

    st.subheader("📊 All 5 Segment Averages")
    display_summary = summary.copy()
    display_summary["Persona"] = [persona_map[i] for i in display_summary.index]
    display_summary["Count"] = df["Cluster"].value_counts().sort_index()
    st.dataframe(display_summary[["Persona", "Count", "Age", "AnnualIncome", "SpendingScore"]], use_container_width=True)
