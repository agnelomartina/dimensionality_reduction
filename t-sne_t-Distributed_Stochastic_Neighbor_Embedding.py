import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

wine = load_wine()
X = wine.data
y = wine.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Apply t-SNE
tsne = TSNE(
    n_components=2,#for visualization
    perplexity=30,#Neighborhood size
    learning_rate=200,#Controls cluster spacing
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

#Visualization
plt.figure(figsize=(6, 5))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y)
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.title("t-SNE Visualization (Wine Dataset)")
plt.show()