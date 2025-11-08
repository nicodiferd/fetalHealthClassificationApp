# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a machine learning project for fetal health classification built as an academic assignment (IME 565 - Week 7 Midterm). The project uses ensemble learning methods to classify fetal health status based on cardiotocography (CTG) data. The architecture follows a **notebook-first training, Streamlit-based deployment** pattern.

## Architecture

### Two-Stage Workflow

This project separates model training (notebook) from deployment (Streamlit app):

1. **fetal.ipynb** - Model Training & Visualization Generation
   - Trains all 4 ML models with train/test split
   - Calculates F1-weighted ensemble for Soft Voting Classifier
   - Generates and saves visualization PNGs to `images/`
   - Serializes models and metadata to `models/` as pickle files
   - Must be run first to generate assets for the Streamlit app

2. **fetal.py** - Streamlit Web Application
   - Loads pre-trained models from `models/` directory
   - Displays saved visualizations from `images/` directory
   - Provides interactive UI for CSV upload and predictions
   - Sidebar-based configuration (model selection + file upload)
   - Tab-based visualization display (4 tabs)
   - Never trains models - only inference

### Core Components

**Jupyter Notebook (`fetal.ipynb`)**:
- Data loading and exploration from `data/fetal_health.csv`
- Train/test split (80/20, random_state=42)
- Four ensemble models: Random Forest, Decision Tree, AdaBoost, Soft Voting Classifier
- Soft Voting uses normalized F1 macro scores as weights
- Weighted feature importance calculation: F_i = Σ(w_m · f_i^(m))
- Saves 10 PNG visualizations + 7 pickle files

**Streamlit App (`fetal.py`)**:
- Loads models via `@st.cache_resource` for performance
- Sidebar: Model selection dropdown + CSV file uploader
- Main area: Sample data format + conditional results display
- Predictions only shown after CSV upload
- Color-coded predictions: Lime (Normal), Yellow (Suspect), Orange (Pathological)
- Tabs: Feature Importance, Confusion Matrix, Classification Report, Model Comparison

### Data Structure

**Training Data** (`data/fetal_health.csv`): 2126 samples, 22 columns
- 21 features from cardiotocography measurements
- 1 target: `fetal_health` (1.0=Normal, 2.0=Suspect, 3.0=Pathological)

**User Data** (`data/fetal_health_user.csv`): 16 samples, 21 features (no labels)

**Feature Categories**:
- Baseline fetal heart rate values
- Accelerations and decelerations (light, severe, prolonged)
- Variability metrics (short-term and long-term)
- Histogram-derived features (width, min, max, peaks, mode, mean, median, variance, tendency)

### Generated Assets

**Models Directory** (`models/`): 7 pickle files
- `rf_model.pkl`, `dt_model.pkl`, `ada_model.pkl`, `voting_model.pkl`
- `feature_importances.pkl` - Dictionary with all 4 models' importances
- `feature_names.pkl` - List of 21 feature names
- `validation_data.pkl` - X_test and y_test for validation metrics

**Images Directory** (`images/`): 11 files
- `feature_importance_{model_name}.png` (4 files) - Top 10 features per model
- `confusion_matrix_{model_name}.png` (4 files) - Individual confusion matrices
- `confusion_matrices_all.png` - All 4 models in 2x2 grid
- `model_comparison.png` - Accuracy and F1 score bar charts
- `fetal_health_image.gif` - Header image for app

## Development Commands

### Initial Setup

```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Complete Workflow (First Time)

```bash
# 1. Train models and generate visualizations (run notebook)
jupyter notebook fetal.ipynb
# Run all cells in the notebook

# 2. Launch Streamlit app
streamlit run fetal.py

# 3. Test with user data
# Upload data/fetal_health_user.csv in the sidebar
```

### Regular Development

```bash
# Run Streamlit app (after notebook has been run once)
streamlit run fetal.py

# Re-train models (if data or models change)
jupyter notebook fetal.ipynb
# Run all cells, then restart Streamlit app
```

## ML Model Details

### Soft Voting Classifier Implementation

The Soft Voting Classifier uses **F1-weighted ensemble**:
1. Train RF, DT, and AdaBoost independently
2. Calculate F1 macro scores on validation set
3. Normalize F1 scores: `weight_m = f1_m / Σf1`
4. Create VotingClassifier with `voting='soft'` and calculated weights
5. Train voting classifier on same training data

### Weighted Feature Importance

For Soft Voting Classifier, feature importance is calculated as:
```
F_i = Σ(w_m · f_i^(m))
```
Where:
- `F_i` = aggregated importance for feature i
- `w_m` = normalized F1 weight for model m
- `f_i^(m)` = feature importance of feature i in model m

## Streamlit App Architecture

### UI Layout

```
├── Header (Title + GIF image)
├── About section
├── Sidebar
│   ├── Model Selection dropdown
│   └── CSV File uploader
├── Sample Data Format (always visible)
└── Results Section (only after CSV upload)
    ├── Prediction Results DataFrame (color-coded)
    └── Model Visualizations (4 tabs)
        ├── Tab 1: Feature Importance
        ├── Tab 2: Confusion Matrix
        ├── Tab 3: Classification Report
        └── Tab 4: Model Comparison
```

### Image Sizing

Images are sized for compact display:
- Header GIF: 400px
- Feature Importance: 600px
- Confusion Matrix: 500px
- Model Comparison charts: 700px

### Prediction Color Coding

Implemented via `style_predictions()` function:
- **Lime background**: Normal (class 1.0)
- **Yellow background**: Suspect (class 2.0)
- **Orange background**: Pathological (class 3.0)

## Important Paths

- Notebook: `fetal.ipynb`
- Streamlit app: `fetal.py`
- Training data: `data/fetal_health.csv`
- User data: `data/fetal_health_user.csv`
- Saved models: `models/*.pkl`
- Visualizations: `images/*.png`
- Documentation: `docs/Col_desc_fetal_health.pdf`

## Key Dependencies

- Python 3.12
- pandas, numpy - Data manipulation
- scikit-learn - ML models and metrics
- matplotlib, seaborn - Visualizations in notebook
- streamlit - Web application framework
- pickle - Model serialization

## Development Notes

- **Academic project** for IME 565 course
- **Notebook must be run first** to generate models and visualizations
- Streamlit app uses `@st.cache_resource` for model loading (loads once)
- All visualizations are pre-generated PNGs (no runtime plotting)
- Train/test split uses `random_state=42` for reproducibility
- Models expect exactly 21 features in specific order (stored in `feature_names.pkl`)
- Validation metrics use the same test set created during training

## Troubleshooting

**App shows "file not found" warnings**:
- Run all cells in `fetal.ipynb` to regenerate visualizations and models

**Predictions fail or show wrong columns**:
- Ensure uploaded CSV has all 21 required features
- Column names must match exactly (spaces, underscores, etc.)

**App is slow to start**:
- Normal on first load (model loading is cached)
- Subsequent interactions should be fast
