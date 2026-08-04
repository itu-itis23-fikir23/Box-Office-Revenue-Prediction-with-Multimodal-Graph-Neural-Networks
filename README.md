# Multi-Modal Movie Revenue Prediction

This project implements a Deep Learning framework to predict movie box office revenue. The system integrates Text (plot summaries), Visual (posters), Graph (cast/crew relations), and Numeric (budget, metadata) features using advanced fusion strategies.

## Project Structure

The codebase is organized by function within the machine learning pipeline: data collection, feature extraction, preprocessing, and model training.

### 1. Data Collection
* `tmdb_data.ipynb`: Script to fetch primary metadata (budget, revenue, overview) and movie posters via the **TMDB API**.
* `omdb_veri_cekme.ipynb`: Script to gather relational data (`imdbID`, `Actors`, `Director`, `Released`) via the **OMDB API**. This data is essential for constructing the Graph Neural Network (GNN).
* `data_analyze.ipynb`: Notebook for Exploratory Data Analysis (EDA), containing revenue distribution plots and dataset statistics.

### 2. Feature Extraction (Embeddings)
* `text_embeddings.ipynb`: Generates semantic embeddings from movie plot summaries using **DistilBERT**.
* `poster_embeddings.ipynb`: Generates visual embeddings from TMDB posters using the **CLIP-ViT** model.
* `gnn_duzetlme_denemesi.ipynb`: Constructs a Knowledge Graph (Actor-Movie-Director) using OMDB data and generates GNN embeddings.
* `numeric_embeddings.ipynb`: Handles raw numerical features.

### 3. Data Preprocessing
* `pkl_create.ipynb`: Aligns all embeddings (Text, Visual, GNN) and applies normalization to numerical features. Produces the final dataset file (`processed_dataset_ready.pkl`), which is directly used for model training.

### 4. Model Architectures
The project explores four distinct architectures to evaluate the impact of relational data (Graph) and attention mechanisms.

| Model ID | Fusion Type | Graph Module | Purpose |
| :--- | :--- | :--- | :--- |
| **M1** | MLP (Concat) | ✗ (Disabled) | **Baseline.** Standard Deep Learning approach without relational data. |
| **M2** | MLP (Concat) | ✓ (Enabled) | **Comparison 1.** Evaluates if GNN features improve basic models. |
| **M3** | Transformer | ✗ (Disabled) | **Comparison 2.** Evaluates if Self-Attention helps without Graph data. |
| **M4** | Transformer | ✓ (Enabled) | **Target Model (Ours).** Dual-Stage Attention & Gated Fusion. Expected to outperform M1, M2, and M3. |

* **Implementation Files:**
    * `dl_proje_m1m2_denemeler.ipynb`: Implementation of M1 and M2.
    * `m3_selfattention.ipynb`: Implementation of M3.
    * `m4_selfattention.ipynb`: Implementation of the final **M4** architecture.
