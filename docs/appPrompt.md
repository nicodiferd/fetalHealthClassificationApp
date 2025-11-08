# App 1: Fetal Health Classification [60 Points]

## Context

Reduction of child mortality is reflected in several of the United Nations’ Sustainable Development Goals and is a key indicator of human progress. The UN expects that by 2030, countries end preventable deaths of newborns and children under 5 years of age, with all countries aiming to reduce under-5 mortality to at least as low as 25 per 1,000 live births. Parallel to notion of child mortality is of course maternal mortality, which accounts for 295,000 deaths during and following pregnancy and childbirth (as of 2017). The vast majority of these deaths (94%) occurred in low-resource settings, and most could have been prevented.

In light of what was mentioned above, Cardiotocograms (CTGs) are a simple and cost accessible option to assess fetal health, allowing healthcare professionals to take action in order to prevent child and maternal mortality. The equipment itself works by sending ultrasound pulses and reading its response, thus shedding light on fetal heart rate, fetal movements, uterine contractions and more.

In this app, health professionals can upload a file containing CTG feature values for fetal health predictions (Normal, Suspect, Pathological). 

Use the following materials and directions to create this app:

## Data Input

- Users can provide input data for predictions by uploading a CSV file.
- Display a sample DataFrame to guide users in formatting their data with the correct columns and structure.
- Users can choose from the following machine learning models: Random Forest, Decision Tree, AdaBoost, and Soft Voting Classifier.

## Output

- When a user uploads a CSV, display the CSV as a DataFrame with additional columns for Predicted Class and Prediction Probability.
- Cells in the Predicted Class column should be colored as follows: Lime for Normal Class, Yellow for Suspect Class, and Orange for Pathological Class.
- Additional materials to display: feature importance plot, confusion matrix, and classification report



## App Resources

- Dataset: 'data/fetal_health.csv'
- Column descriptions for this dataset: 'docs/Col_desc_fetal_health.pdf'
- Image file for the app: 'images/fetal_health_image.gif'
- Use this dataset to get predictions:  'data/fetal_health_user.csv'
- Tutorial on implementing AdaBoost: Check this link Link[https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html]
- Tutorial on implementing Soft Voting Classifier: Check this link[https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html]

## Notes on Implementing Soft Voting Classifier

A Soft Voting Classifier is an ensemble learning technique used in machine learning to combine the predictions of multiple models (often called "base models" or "weak learners") to improve overall predictive accuracy. Instead of relying on the prediction from a single model, it takes into account the predictions from multiple models, making it more robust and often better at generalizing across different data sets.

### Directions on Implementing Soft Voting Classifier:

1. Define the ML models to include in the voting ensemble: Random Forest, Decision Tree, and AdaBoost.
2. Initialize the VotingClassifier by passing a list of tuples containing model names and model objects.
3. Use voting = 'soft' to enable soft voting.
4. Weight Assignment: To give more importance to certain models, use the weights parameter. Calculate the F1 macro scores of each individual ML model, normalize them, and use these values as weights—thereby assigning higher weights to models with better predictive performance.
5. Train the VotingClassifier on your training data using .fit()
6. Use .predict() and .predict_proba() on test data to make predictions.

### Calculate Weighted Feature Importance for Soft Voting Classifier:

For each input feature, compute a weighted sum of the feature importance values from each model, using the normalized F1 macro scores as weights. This calculation provides a combined feature importance score that highlights features emphasized by more accurate models.



Let:
- $f_i^{(m)}$ be the feature importance of the $i$-th feature in the $m$-th model.
- $w_m$ be the normalized F1 macro score weight of the $m$-th model.
- $F_i$ be the final aggregated importance of the $i$-th feature.

The aggregated feature importance $F_i$ for feature $i$ is calculated as:

$$
F_i = \sum_{m=1}^M w_m \cdot f_i^{(m)}
$$




