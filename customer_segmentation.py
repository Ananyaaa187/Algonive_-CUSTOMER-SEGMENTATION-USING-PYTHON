# -------------------------------
# CUSTOMER SEGMENTATION USING PYTHON
# -------------------------------

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Step 2: Load the dataset
data = pd.read_csv("Mall_Customers.csv")
print("✅ Dataset Loaded Successfully!\n")
print(data.head())

# Step 3: Data Summary
print("\n--- Dataset Info ---")
print(data.info())
print("\nMissing Values:\n", data.isnull().sum())

# Step 4: Visualize Gender Distribution
sns.countplot(x='Gender', data=data, palette='Set2')
plt.title("Gender Distribution")
plt.show()

# Step 5: Feature Selection
X = data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# Step 6: Data Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 7: Find Optimal Number of Clusters (Elbow Method)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# Step 8: Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(X_scaled)

# Step 9: Visualize Clusters
plt.figure(figsize=(8,6))
sns.scatterplot(x=data['Annual Income (k$)'],
                y=data['Spending Score (1-100)'],
                hue=data['Cluster'],
                palette='tab10',
                s=100)
plt.title("Customer Segmentation Clusters")
plt.show()

# Step 10: Display Cluster Samples
print("\n✅ Clustering Done! Here are few results:")
print(data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Cluster']].head(10))
