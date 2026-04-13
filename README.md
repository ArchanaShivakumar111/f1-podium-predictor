# 🏎️ F1 Podium Prediction System — 2026 Season

A linear algebra pipeline that predicts Formula 1 podium finishers for upcoming 2026 races using real timing data from the FastF1 API.

Built for **UE24MA241B (Linear Algebra)** at **PES University, Bengaluru**.

---

## What it does

The model is trained on the completed 2025 season and the first three 2026 races (Australia, China, Japan). It encodes each driver-race as a row in a feature matrix and uses **Weighted Least Squares** to learn a coefficient vector that maps driver features to finishing positions. The trained model is then applied to upcoming race qualifying and practice data to predict the podium.

---

## The 8-Step Linear Algebra Pipeline

| Step | Concept | What it does |
|------|---------|-------------|
| 1 | Matrix Representation | Encodes FastF1 data as A ∈ ℝⁿˣ⁵ with target vector b and weight vector W |
| 2 | RREF / Gaussian Elimination | Confirms rank(A) = 5 — all features linearly independent |
| 3 | SVD / Column & Null Space | Verifies dim(Col A) = 5, null space trivial |
| 4 | Correlation / Basis Selection | Checks no redundant features exist |
| 5 | Gram-Schmidt / QR | Orthogonalises features — verifies QᵀQ = I |
| 6 | Weighted Least Squares | Solves x̂ = (AᵀWA)⁻¹AᵀWb — the core prediction engine |
| 7 | Eigenanalysis | Computes eigenvalues of AᵀWA, identifies Tire Strategy as dominant predictor |
| 8 | Podium Output | Applies x̂ to test race features, ranks drivers, outputs top 3 |

---

## The 5 Features

- **C1** — Qualifying gap from pole (seconds)
- **C2** — Tire strategy factor (compound × age)
- **C3** — Environmental index (track temperature + rainfall)
- **C4** — Mean race lap / FP2 pace (seconds)
- **C5** — Pitstop duration (seconds)

### Weight Scheme
2026 completed races → **3.0×** | Late 2025 rounds → **1.5×** | Early 2025 rounds → **0.5×**

---

## Key Finding

Eigenanalysis of AᵀWA shows that **PC1 explains 83.1% of variance**, with **Tire Strategy Factor** as the dominant loading (0.70). Under the new 2026 technical regulations, tire strategy is a stronger predictor of race outcome than qualifying position.

---

## How to Run

1. Open `f1_2026_predictor6.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Run Cell 1 (installs dependencies and mounts Google Drive)
3. Run all remaining cells in order
4. Click **▶ Predict Next Race**

---

## Dependencies

- [FastF1](https://github.com/theOehrly/Fast-F1) — official F1 timing data
- NumPy — all matrix operations
- Matplotlib — visualisations
- pandas — data handling
- ipywidgets — interactive UI

---
