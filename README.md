# Matrix Methods & Tensor Decomposition in Data Science

A progressive, hands-on exploration of **matrix factorizations, spectral methods, and kernelized learning**—bridging numerical linear algebra from scratch with practical applications in dimensionality reduction, computer vision, clustering, and nonlinear regression/classification.

---

## The Story: From Linear Systems to Nonlinear Learning

Data science relies on transforming high-dimensional, noisy, or non-linearly structured data into representations we can solve, compress, and interpret. This repository tells that story in three acts:

1. **Act I — Foundations of Numerical Linear Algebra (`01`–`02`)**  
   We begin by building orthogonal transformations (**Householder QR**) from first principles and using them to solve overdetermined **least-squares** problems—demonstrating why orthogonal factorization outperforms normal equations when matrices are ill-conditioned.
2. **Act II — Low-Rank Matrix Factorizations (`03`–`05`)**  
   Next, we move from exact decompositions to **low-rank approximations** that uncover latent structure:
   - **SVD** gives the optimal rank-$k$ approximation in Frobenius/spectral norm (applied to MNIST digit classification and US Supreme Court voting records).
   - **CUR Factorization** trades spectral optimality for **interpretability**, approximating a matrix using actual columns and rows via leverage-score sampling and projection-based interpolation.
   - **Nonnegative Matrix Factorization (NMF)** enforces nonnegativity to learn **parts-based representations** (e.g., facial features on Olivetti Faces) using Alternating Least Squares (ALS), Multiplicative Updates, and SVD-based initialization.
3. **Act III — Spectral & Kernel Methods (`06`–`08`)**  
   Finally, we tackle **non-linearly separable data** where linear projections and Euclidean $k$-means fail:
   - **Spectral Clustering** embeds data via eigenvectors of **Graph Laplacians** (unnormalized, random-walk, and symmetric normalized) to separate non-convex manifolds and segment images.
   - **Kernel Ridge Regression** and **Kernel SVMs** use the kernel trick (Polynomial & Gaussian RBF kernels) to perform linear regression and maximum-margin classification in implicit high-dimensional feature spaces.

---

## Notebook Roadmap

### Part I: Numerical Linear Algebra & Least Squares
| # | Notebook | Core Methods | Applications & Key Takeaways |
|---|---|---|---|
| 01 | [QR Decomposition](notebooks/01_qr_decomposition.ipynb) | Householder reflectors, QR factorization | Implementing orthogonalization from scratch and verifying $A = QR$ stability |
| 02 | [Least Squares & QR](notebooks/02_least_squares_and_qr.ipynb) | Linear/nonlinear least squares, polynomial & exponential ansatz, Normal Equations vs. QR | Fitting noisy data and comparing numerical conditioning of QR vs. $A^TA$ |

### Part II: Low-Rank Matrix Factorizations
| # | Notebook | Core Methods | Applications & Key Takeaways |
|---|---|---|---|
| 03 | [Singular Value Decomposition (SVD)](notebooks/03_singular_value_decomposition.ipynb) | Truncated SVD, subspace projection | Subspace-based MNIST digit classification & low-rank approximation of US Supreme Court votes |
| 04 | [CUR Matrix Factorization](notebooks/04_cur_factorization.ipynb) | Leverage-score sampling, projection-based interpolation | Interpretable low-rank matrix approximation for image compression & tabular data |
| 05 | [Nonnegative Matrix Factorization (NMF)](notebooks/05_nonnegative_matrix_factorization.ipynb) | Alternating Least Squares (ALS), Multiplicative Updates, SVD initialization | Parts-based decomposition of Olivetti Faces and convergence/initialization analysis |

### Part III: Spectral & Kernel Methods
| # | Notebook | Core Methods | Applications & Key Takeaways |
|---|---|---|---|
| 06 | [Spectral Clustering](notebooks/06_spectral_clustering.ipynb) | Unnormalized, random-walk ($L_w$), and symmetric ($L_s$) Graph Laplacians | Separating concentric circles/moons where $k$-means fails; image segmentation |
| 07 | [Kernel Ridge Regression](notebooks/07_kernel_ridge_regression.ipynb) | Ridge regression, explicit feature maps, Gaussian RBF & Polynomial kernels | Nonlinear regression, bias-variance trade-off across polynomial degrees, and income prediction |
| 08 | [Classification & Kernel Methods](notebooks/08_classification_and_kernel_methods.ipynb) | Logistic Regression, Linear SVM, Gaussian RBF SVM, Soft-Margin ($C$, $\gamma$) | Decision boundaries on non-linearly separable `make_moons` data |

---

## Repository Structure

```text
Matrix_and_Tensor_Decomposition/
├── notebooks/
│   ├── 01_qr_decomposition.ipynb
│   ├── 02_least_squares_and_qr.ipynb
│   ├── 03_singular_value_decomposition.ipynb
│   ├── 04_cur_factorization.ipynb
│   ├── 05_nonnegative_matrix_factorization.ipynb
│   ├── 06_spectral_clustering.ipynb
│   ├── 07_kernel_ridge_regression.ipynb
│   └── 08_classification_and_kernel_methods.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/InjamamKarim/Matrix_and_Tensor_Decomposition.git
   cd Matrix_and_Tensor_Decomposition
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Launch Jupyter**
   ```bash
   jupyter lab
   ```
   Open any notebook in `notebooks/` in sequential order (`01` through `08`).

---

## Notes on Datasets

- **Built-in / Auto-downloaded datasets:** MNIST (`tensorflow.keras.datasets`), Olivetti Faces (`sklearn.datasets.fetch_olivetti_faces`), and synthetic benchmarks (`make_circles`, `make_moons`) are loaded directly via Python libraries.
- **External course datasets:** Notebooks `03`, `04`, `06`, and `07` reference external files (`supreme_court.csv`, `20170423_140149_eighth_resolution.png`, and `KRR_example.csv`) that are not bundled in this repository; saved outputs and plots remain preserved in the notebooks for reference.
