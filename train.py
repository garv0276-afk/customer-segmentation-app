import joblib
import pandas as pd
from scipy import cluster
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
df=pd.read_csv("customers.csv")
df = df.rename(columns={
    "Annual Income (k$)": "AnnualIncome",
    "Spending Score (1-100)": "SpendingScore"
})

features = ["Age", "AnnualIncome", "SpendingScore"]
X = df[features]    
n_clusters=5
cluster_pipeline=Pipeline(steps=[("scaler",StandardScaler()),("kmeans",KMeans(n_clusters=n_clusters,random_state=42,n_init=10))])
df["Cluster"]= cluster_pipeline.fit_predict(X)
X_scaled = cluster_pipeline.named_steps["scaler"].transform(X)
sil_score =silhouette_score(X_scaled , df["Cluster"])
print(f"silhouette score for {n_clusters} clusters: {sil_score}")
cluster_summmary= df.groupby("Cluster")[features].mean().round(1)
print(cluster_summmary)
pca=PCA(n_components=3, random_state=42)
pca_coords = pca.fit_transform(X_scaled)
df["PCA1"] = pca_coords[:, 0]
df["PCA2"] = pca_coords[:, 1]
df["PCA3"] = pca_coords[:, 2]
joblib.dump({"pipeline": cluster_pipeline, "pca": pca, "features": features}, "segmentation_model.joblib")
df.to_csv("segmented_customers.csv", index=False)
