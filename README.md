# 🧬 Customer Segmentation & Persona Intelligence

An unsupervised machine learning web application that groups retail customers into actionable behavioral segments using **K-Means Clustering** and visualizes them in an interactive **3D PCA** space.

🔗 **Live App:** [Open 3D Customer Segmentation Explorer](https://customer-segmentation-app-cqns7e2tkfabyuz9erkte4.streamlit.app)



---

### 🚀 Key Features
* **Unsupervised Clustering Pipeline:** Standardizes customer `Age`, `AnnualIncome`, and `SpendingScore` with `StandardScaler` and groups shoppers into 5 behavioral clusters using `KMeans`.
* **Interactive 3D PCA Galaxy:** Projects customer features onto 3 principal components (`PCA1`, `PCA2`, `PCA3`) with a live gold diamond marker tracking where any new shopper profile lands in real time.
* **Automated Persona & Marketing Playbook:** Dynamically maps each cluster's financial averages into business personas (such as *VIP High-Spend Loyalists* and *Affluent Careful Savers*) alongside tailored marketing strategies.

---

### 📊 Discovered Customer Personas
| Segment | Typical Profile | Recommended Strategy |
| :--- | :--- | :--- |
| **VIP High-Spend Loyalists** | High Income, High Spending Score | Early access to premium launches & VIP loyalty perks |
| **Affluent Careful Savers** | High Income, Low Spending Score | Value-driven bundles & high-ticket product highlights |
| **Young Trend & Impulse Buyers** | Lower Income, High Spending Score | Flash sales, social drops & flexible payment offers |
| **Budget-Conscious Shoppers** | Lower Income, Low Spending Score | Essential value packs, coupons & free-shipping thresholds |
| **Steady Core Middle-Market** | Moderate Income & Spending Score | Seasonal newsletters & cross-sell recommendations |

---

### 🛠️ Tech Stack
* **Machine Learning & Data:** Python, Pandas, NumPy, Scikit-Learn (`KMeans`, `PCA`, `StandardScaler`, `Pipeline`), Joblib
* **Frontend & Visualization:** Streamlit, Plotly
* **Deployment:** GitHub + Streamlit Community Cloud

---

### 💻 Run Locally
```bash
git clone https://github.com
cd customer-segmentation-app
pip install -r requirements.txt
streamlit run app.py
