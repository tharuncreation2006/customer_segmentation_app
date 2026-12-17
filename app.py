"""Customer Segmentation Dashboard  |  run with:  streamlit run app.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")
BASE = Path(__file__).parent
INC, SPD = "Annual Income (k$)", "Spending Score (1-100)"

STRATEGIES = {
    "Premium Customers": {
        "who": "High income, high spending.",
        "marketing": "Premium offers, loyalty rewards and exclusive products.",
        "promo": "Early access to new collections, VIP events, members-only bundles.",
        "retention": "Dedicated concierge/priority support, tiered loyalty status, anniversary gifts."},
    "Budget Customers": {
        "who": "Low income, low spending.",
        "marketing": "Discounts, coupons and affordable products.",
        "promo": "Clearance sales, buy-one-get-one deals, value bundles.",
        "retention": "Points on every purchase, price-drop alerts, student/senior pricing."},
    "Potential Customers": {
        "who": "High income but low spending - untapped potential.",
        "marketing": "Personalised recommendations and promotional campaigns.",
        "promo": "Targeted high-value product spotlights, limited-time premium trials.",
        "retention": "Surveys to learn what is missing, re-engagement emails, personal shopper offers."},
    "Frequent Spenders": {
        "who": "Low/moderate income, high spending.",
        "marketing": "Loyalty programmes and personalised product suggestions.",
        "promo": "Spend-and-save rewards, flash sales, trend-driven products.",
        "retention": "Gamified loyalty points, referral bonuses, easy instalment options."},
    "Average Customers": {
        "who": "Moderate income, moderate spending.",
        "marketing": "Seasonal offers and customer engagement campaigns.",
        "promo": "Festival/seasonal discounts, upgrade nudges, cross-sell bundles.",
        "retention": "Regular newsletters, birthday offers, simple loyalty cards."},
}


def level(v, lo, hi):
    return "Low" if v < lo else ("High" if v >= hi else "Medium")


def name_segment(inc, spend):
    i, s = level(inc, 40, 70), level(spend, 40, 60)
    if i == "High" and s == "High":
        return "Premium Customers"
    if i == "Low" and s == "Low":
        return "Budget Customers"
    if i == "High" and s == "Low":
        return "Potential Customers"
    if i in ("Low", "Medium") and s == "High":
        return "Frequent Spenders"
    return "Average Customers"


@st.cache_data
def load_and_segment(k: int):
    df = pd.read_csv(BASE / "dataset" / "Mall_Customers.csv").drop_duplicates().dropna().reset_index(drop=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[[INC, SPD]])
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(X)
    df["Cluster"] = km.labels_
    cent = scaler.inverse_transform(km.cluster_centers_)
    names = {c: name_segment(*cent[c]) for c in range(k)}
    # keep names unique if K != 5
    seen = {}
    for c in range(k):
        n = names[c]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[c] = f"{n} #{seen[n]}"
    df["Segment"] = df["Cluster"].map(names)
    return df, cent, names, silhouette_score(X, km.labels_)


# ---------------- sidebar ----------------
st.sidebar.title("🛍️ Customer Segmentation")
page = st.sidebar.radio("Go to", ["Overview", "Customer Segments", "Customer Analysis",
                                  "Customer Search", "Business Recommendations"])
k = st.sidebar.slider("Number of clusters (K)", 2, 8, 5)
df, centroids, seg_names, sil = load_and_segment(k)
st.sidebar.caption(f"Silhouette score: **{sil:.3f}**")
palette = sns.color_palette("Set2", k)

# ---------------- pages ----------------
if page == "Overview":
    st.title("Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", len(df))
    c2.metric("Total segments", df["Segment"].nunique())
    c3.metric("Average income (k$)", f"{df[INC].mean():.1f}")
    c4.metric("Average spending score", f"{df[SPD].mean():.1f}")
    st.subheader("Dataset preview")
    st.dataframe(df.head(10), width='stretch')

elif page == "Customer Segments":
    st.title("Customer Segments")
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Cluster distribution")
        counts = df["Segment"].value_counts()
        fig, ax = plt.subplots()
        ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
               colors=sns.color_palette("Set2", len(counts)))
        st.pyplot(fig)
    with right:
        st.subheader("Income vs spending")
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for c in range(k):
            sub = df[df["Cluster"] == c]
            ax.scatter(sub[INC], sub[SPD], s=50, color=palette[c], edgecolor="k", linewidth=0.3,
                       label=seg_names[c])
        ax.scatter(centroids[:, 0], centroids[:, 1], s=250, c="red", marker="X", edgecolor="k", label="Centroids")
        ax.set_xlabel(INC); ax.set_ylabel(SPD); ax.legend(fontsize=8)
        st.pyplot(fig)
    st.subheader("Cluster characteristics")
    summary = df.groupby("Segment").agg(
        Customers=("CustomerID", "count"), Avg_Age=("Age", "mean"),
        Avg_Income=(INC, "mean"), Avg_Spending=(SPD, "mean"),
        Female_pct=("Gender", lambda g: (g == "Female").mean() * 100),
        Male_pct=("Gender", lambda g: (g == "Male").mean() * 100)).round(1)
    summary["Pct_of_Total"] = (summary["Customers"] / len(df) * 100).round(1)
    st.dataframe(summary, width='stretch')
    st.download_button("⬇️ Download segmented customers (CSV)",
                       df.to_csv(index=False).encode(), "segmented_customers.csv", "text/csv")

elif page == "Customer Analysis":
    st.title("Customer Analysis")
    seg_filter = st.multiselect("Filter segments", sorted(df["Segment"].unique()),
                                default=sorted(df["Segment"].unique()))
    d = df[df["Segment"].isin(seg_filter)]
    a, b = st.columns(2)
    with a:
        st.subheader("Age distribution")
        fig, ax = plt.subplots(); sns.histplot(d["Age"], bins=15, kde=True, ax=ax); st.pyplot(fig)
        st.subheader("Income analysis")
        fig, ax = plt.subplots(); sns.boxplot(data=d, x="Segment", y=INC, ax=ax)
        ax.tick_params(axis="x", rotation=30); st.pyplot(fig)
    with b:
        st.subheader("Gender distribution")
        fig, ax = plt.subplots(); sns.countplot(data=d, x="Segment", hue="Gender", ax=ax)
        ax.tick_params(axis="x", rotation=30); st.pyplot(fig)
        st.subheader("Spending behaviour")
        fig, ax = plt.subplots(); sns.boxplot(data=d, x="Segment", y=SPD, ax=ax)
        ax.tick_params(axis="x", rotation=30); st.pyplot(fig)

elif page == "Customer Search":
    st.title("Customer Search")
    cid = st.number_input("Enter Customer ID", int(df["CustomerID"].min()), int(df["CustomerID"].max()),
                          int(df["CustomerID"].min()), step=1)
    row = df[df["CustomerID"] == cid]
    if row.empty:
        st.warning("Customer not found.")
    else:
        r = row.iloc[0]
        st.success(f"Customer {cid} belongs to: **{r['Segment']}**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Gender", r["Gender"]); c2.metric("Age", int(r["Age"]))
        c3.metric("Annual income (k$)", int(r[INC])); c4.metric("Spending score", int(r[SPD]))
        info = STRATEGIES.get(r["Segment"].split(" #")[0])
        if info:
            st.info(f"**Recommended approach:** {info['marketing']}")

elif page == "Business Recommendations":
    st.title("Business Recommendations")
    sizes = df["Segment"].value_counts()
    for seg in sorted(df["Segment"].unique()):
        info = STRATEGIES.get(seg.split(" #")[0])
        if not info:
            continue
        with st.expander(f"{seg}  -  {sizes[seg]} customers ({sizes[seg] / len(df):.0%})", expanded=True):
            st.markdown(f"**Profile:** {info['who']}")
            st.markdown(f"**Marketing strategy:** {info['marketing']}")
            st.markdown(f"**Targeted promotions:** {info['promo']}")
            st.markdown(f"**Retention:** {info['retention']}")
