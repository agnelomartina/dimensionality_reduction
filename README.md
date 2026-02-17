PCA reduces dimensions by transforming correlated features into
fewer uncorrelated components while preserving maximum variance.

Why PCA is Used
 1. Dimensionality Reduction
Converts high-dimensional data → lower dimensions
Example: 100 features → 10 components

2. Removes Multicollinearity
Many features are correlated (e.g., height, weight, BMI)
PCA creates uncorrelated (orthogonal) components

3. Noise Reduction
Low-variance components often represent noise
PCA discards them

How PCA Works (Conceptual Flow)
Original Data (13 features)
        │
        ├── Standardization
        │
        ├── Covariance Matrix
        │
        ├── Eigenvectors (directions)
        │
        ├── Eigenvalues (importance)
        │
        └── Top 2 Principal Components

PCA uses eigenvectors to find the best directions to project data
 and eigenvalues to decide which directions matter most.

 PCA vs Feature Selection
        PCA	                            Feature Selection
 Creates new features	                 Selects existing
Loses interpretability	                  Retains meaning
Removes correlation	                    May keep correlation


We’ll use load_wine, which is perfect for PCA because it has many correlated features.
What you’ll see as a result:
1. 3 wine classes separated
2.Data compressed from 13D → 2D
3. Minimal information loss

Because:
PCA creates new meaningful features
Each component is a combination of original features
Unlike feature selection, PCA extracts new features
_____________________________________________________________________________________________________
t-SNE is a non-linear dimensionality reduction technique mainly
used for visualizing high-dimensional data in 2D or 3D.

Why t-SNE is Needed (Even When PCA Exists)
PCA:
Linear
Preserves global variance

t-SNE:
Non-linear
Preserves local structure (neighborhoods)

t-SNE converts distances into probabilities, preserves local similarity,
 uses KL divergence for optimization, and provides superior visualization
of complex high-dimensional data compared to linear methods.

Step                    Concept
Probabilities	    Preserve local structure
Perplexity	        Neighborhood size
t-distribution	    Avoid crowding
KL divergence	    Similarity matching
Gradient descent	Optimization

Analogy:

PCA = a straight ruler that measures overall spread of data.
t-SNE = a rubber band that stretches and bends to keep neighbors together.
