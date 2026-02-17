import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

wine = load_wine()
X = wine.data
y = wine.target
feature_names = wine.feature_names

#using standard scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#applying PCA to reduce to 2 dimensions
pca=PCA(n_components=2)
x_pca=pca.fit_transform(X_scaled)

#visualizing PCA result
plt.figure(figsize=(6, 5))
plt.scatter(x_pca[:, 0], x_pca[:, 1], c=y)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA on Wine Dataset")
plt.show()

pca_df = pd.DataFrame( x_pca,columns=['PC1', 'PC2'])
print(pca_df.head())