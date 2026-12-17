import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("# Customer Segmentation Using K-Means Clustering\nPython + Scikit-learn | Mall Customers dataset\n\n**Workflow:** load → clean → EDA → scale → elbow & silhouette → K-Means → visualise → segment analysis → export.")

md("## Step 1–2: Setup, Data Collection and Loading")
code("""
import os, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
CHARTS = '../outputs/charts'
os.makedirs(CHARTS, exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(f'{CHARTS}/{name}.png', dpi=150); plt.show()

df = pd.read_csv('../dataset/Mall_Customers.csv')
df.head()
""")
code("""
print('Rows, columns:', df.shape)
print('\\nMissing values:\\n', df.isnull().sum())
print('\\nDuplicate rows:', df.duplicated().sum())
print('Duplicate CustomerIDs:', df['CustomerID'].duplicated().sum())
df.info()
""")
code("df.describe()")

md("**Feature guide:** `CustomerID` (unique id), `Gender` (Male/Female), `Age`, `Annual Income (k$)`, `Spending Score (1-100)` (assigned by the mall based on behaviour).")

md("## Step 3: Exploratory Data Analysis")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df['Age'], bins=15, kde=True, ax=ax[0], color='steelblue'); ax[0].set_title('Age Distribution')
gc = df['Gender'].value_counts()
ax[1].pie(gc, labels=gc.index, autopct='%1.1f%%', colors=['#e377c2', '#1f77b4'], startangle=90); ax[1].set_title('Gender Distribution')
save('01_age_gender')
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df['Annual Income (k$)'], bins=15, kde=True, ax=ax[0], color='seagreen'); ax[0].set_title('Annual Income Distribution')
sns.histplot(df['Spending Score (1-100)'], bins=15, kde=True, ax=ax[1], color='darkorange'); ax[1].set_title('Spending Score Distribution')
save('02_income_spending_dist')
""")
code("""
print(df.groupby('Gender')[['Age','Annual Income (k$)','Spending Score (1-100)']].mean().round(1))
hi = df[df['Spending Score (1-100)'] >= 70]; lo = df[df['Spending Score (1-100)'] <= 30]
print(f'\\nHigh spenders (>=70): {len(hi)} | Low spenders (<=30): {len(lo)}')
""")
code("""
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', hue='Gender', s=60)
plt.title('Income vs Spending Score'); save('03_income_vs_spending')
""")
code("""
plt.figure(figsize=(6, 5))
corr = df[['Age','Annual Income (k$)','Spending Score (1-100)']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f'); plt.title('Correlation Heatmap')
save('04_correlation_heatmap')
""")
md("**Observation:** income and spending score are almost uncorrelated overall, but the scatter plot shows distinct blobs, which is the ideal situation for clustering. Age has a mild negative relationship with spending score.")

md("## Step 4: Data Preprocessing")
code("""
df = df.drop_duplicates().dropna().reset_index(drop=True)
df['Gender_Code'] = df['Gender'].map({'Female': 0, 'Male': 1})   # encoded for later experiments
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print('Scaled mean ~', X_scaled.mean(axis=0).round(3), '| std ~', X_scaled.std(axis=0).round(3))
""")

md("## Step 5–6: Optimal K — Elbow Method and Silhouette Score")
code("""
K_RANGE = range(2, 11)
wcss, sil = [], []
for k in K_RANGE:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42).fit(X_scaled)
    wcss.append(km.inertia_); sil.append(silhouette_score(X_scaled, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(list(K_RANGE), wcss, 'o-'); ax[0].set_title('Elbow Method (WCSS)'); ax[0].set_xlabel('K'); ax[0].set_ylabel('WCSS')
ax[1].plot(list(K_RANGE), sil, 's-', color='crimson'); ax[1].set_title('Silhouette Score'); ax[1].set_xlabel('K'); ax[1].set_ylabel('Score')
save('05_elbow_silhouette')
pd.DataFrame({'K': list(K_RANGE), 'WCSS': np.round(wcss, 2), 'Silhouette': np.round(sil, 4)})
""")
md("The elbow flattens at **K = 5** and the silhouette score is at/near its peak there, so we use 5 segments.")

md("## Step 7: Customer Segmentation (K = 5)")
code("""
K = 5
kmeans = KMeans(n_clusters=K, init='k-means++', n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)
print('Silhouette score (K=5):', round(silhouette_score(X_scaled, df['Cluster']), 4))
centroids = scaler.inverse_transform(kmeans.cluster_centers_)   # back to original units
centroids_df = pd.DataFrame(centroids, columns=features).round(1)
centroids_df
""")
md("Cluster numbers are arbitrary, so we name each segment from its **actual** centroid (income / spending relative to the dataset median-based thresholds), instead of assuming a label order.")
code("""
def level(v, lo, hi):
    return 'Low' if v < lo else ('High' if v >= hi else 'Medium')

def name_segment(inc, spend):
    i, s = level(inc, 40, 70), level(spend, 40, 60)
    if i == 'High' and s == 'High': return 'Premium Customers'
    if i == 'Low'  and s == 'Low':  return 'Budget Customers'
    if i == 'High' and s == 'Low':  return 'Potential Customers'
    if i in ('Low', 'Medium') and s == 'High': return 'Frequent Spenders'
    return 'Average Customers'

seg_names = {c: name_segment(*centroids[c]) for c in range(K)}
print(seg_names)
df['Segment'] = df['Cluster'].map(seg_names)
df[['CustomerID','Gender','Age'] + features + ['Cluster','Segment']].head(10)
""")

md("## Step 8: Visualise Customer Segments")
code("""
plt.figure(figsize=(10, 7))
palette = sns.color_palette('Set2', K)
for c in range(K):
    sub = df[df['Cluster'] == c]
    plt.scatter(sub[features[0]], sub[features[1]], s=60, color=palette[c], label=f'{seg_names[c]} (C{c})', edgecolor='k', linewidth=0.3)
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='red', marker='X', edgecolor='black', label='Centroids')
plt.xlabel('Annual Income (k$)'); plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments (K-Means, K=5)'); plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
save('06_customer_segments')
""")

md("## Step 9: Customer Segment Analysis")
code("""
summary = df.groupby('Segment').agg(
    Customers=('CustomerID', 'count'),
    Avg_Age=('Age', 'mean'),
    Avg_Income=('Annual Income (k$)', 'mean'),
    Avg_Spending=('Spending Score (1-100)', 'mean'),
    Female_pct=('Gender', lambda g: (g == 'Female').mean() * 100),
    Male_pct=('Gender', lambda g: (g == 'Male').mean() * 100),
).round(1)
summary['Pct_of_Total'] = (summary['Customers'] / len(df) * 100).round(1)
summary
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
order = summary.sort_values('Customers', ascending=False).index
sns.countplot(data=df, y='Segment', order=order, ax=ax[0], palette='Set2'); ax[0].set_title('Customers per Segment')
sns.boxplot(data=df, x='Segment', y='Age', order=order, ax=ax[1], palette='Set2'); ax[1].set_title('Age by Segment'); ax[1].tick_params(axis='x', rotation=30)
sns.countplot(data=df, x='Segment', hue='Gender', order=order, ax=ax[2]); ax[2].set_title('Gender by Segment'); ax[2].tick_params(axis='x', rotation=30)
save('07_segment_analysis')
""")
code("""
strategies = {
 'Premium Customers':   'Premium offers, loyalty rewards and exclusive products.',
 'Budget Customers':    'Discounts, coupons and affordable products.',
 'Potential Customers': 'Personalised recommendations and promotional campaigns.',
 'Frequent Spenders':   'Loyalty programmes and personalised product suggestions.',
 'Average Customers':   'Seasonal offers and customer engagement campaigns.',
}
rep = summary[['Customers','Avg_Income','Avg_Spending']].copy()
rep['Strategy'] = rep.index.map(strategies)
rep
""")

md("## Step 10: Export Results")
code("""
out = df[['CustomerID','Gender','Age'] + features + ['Cluster','Segment']]
out.to_csv('../outputs/segmented_customers.csv', index=False)
summary.to_csv('../outputs/segment_summary.csv')
print('Saved', out.shape, 'rows to outputs/segmented_customers.csv')
""")

md("## Optional: experiment with Age (3-feature clustering)\nThis is exploratory; it does not change the exported results above.")
code("""
f3 = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X3 = StandardScaler().fit_transform(df[f3])
for k in range(2, 9):
    lbl = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X3)
    print(k, round(silhouette_score(X3, lbl), 4))
""")
nb['cells'] = C
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
nbf.write(nb, 'notebooks/customer_segmentation.ipynb')
