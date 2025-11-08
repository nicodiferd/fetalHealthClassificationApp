import streamlit as st
import pandas as pd
from sklearn.metrics import classification_report
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(page_title="Fetal Health Classification", layout="wide")

# make a cache resource for the models and data
@st.cache_resource
def load_models_and_data():
    # Load models
    with open('models/rf_model.pkl', 'rb') as f:
        rf_model = pickle.load(f)
    with open('models/dt_model.pkl', 'rb') as f:
        dt_model = pickle.load(f)
    with open('models/ada_model.pkl', 'rb') as f:
        ada_model = pickle.load(f)
    with open('models/voting_model.pkl', 'rb') as f:
        voting_model = pickle.load(f)
    # Load feature names
    with open('models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    # Load validation data
    with open('models/validation_data.pkl', 'rb') as f:
        validation_data = pickle.load(f)
    # Load original dataset for sample display
    df = pd.read_csv('data/fetal_health.csv')
    models = {
        'Random Forest': rf_model,
        'Decision Tree': dt_model,
        'AdaBoost': ada_model,
        'Soft Voting Classifier': voting_model
    }

    return models, feature_names, validation_data, df


def get_class_name(class_num):
    # Convert class number to name
    class_map = {1.0: 'Normal', 2.0: 'Suspect', 3.0: 'Pathological'}
    return class_map.get(class_num, 'Unknown')

# used ai for style helper function logic to be able to color code the predictions
def style_predictions(row):
    # Apply color styling to predicted class column
    styles = [''] * len(row)
    if 'Predicted Class' in row.index:
        pred_idx = row.index.get_loc('Predicted Class')
        class_value = row['Predicted Class']
        if 'Normal' in str(class_value):
            styles[pred_idx] = 'background-color: lime'
        elif 'Suspect' in str(class_value):
            styles[pred_idx] = 'background-color: yellow'
        elif 'Pathological' in str(class_value):
            styles[pred_idx] = 'background-color: orange'
    return styles


# Main app
def main():
    # Header
    st.title("Fetal Health Classification")
    st.image('images/fetal_health_image.gif', width=400)

    st.markdown("""
    ### About
    This application uses machine learning to classify fetal health status based on Cardiotocography (CTG) data.
    Upload a CSV file with CTG measurements to get predictions: **Normal**, **Suspect**, or **Pathological**.
    """)

    # Load pre-trained models and data
    models, feature_names, validation_data, df = load_models_and_data()

    X_test = validation_data['X_test']
    y_test = validation_data['y_test']

    # Sidebar - Model selection and file upload
    st.sidebar.header("Configuration")

    model_choice = st.sidebar.selectbox(
        "Choose a machine learning model:",
        list(models.keys())
    )

    st.sidebar.subheader("Upload Data")
    uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

    selected_model = models[model_choice]

    # Display sample data format
    st.subheader("Sample Data Format")
    st.write("Your CSV file should have the following columns and structure:")
    sample_df = df.drop('fetal_health', axis=1).head()
    st.dataframe(sample_df)

    # Need to create an if statement to check if the file is uploaded - ran into errors when i didnt have this
    # Only show prediction results if file is uploaded
    if uploaded_file is not None:
        # Read uploaded data
        user_data = pd.read_csv(uploaded_file)
        # Check if required columns exist
        missing_cols = [col for col in feature_names if col not in user_data.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            # Make predictions
            X_user = user_data[feature_names]
            predictions = selected_model.predict(X_user)
            probabilities = selected_model.predict_proba(X_user)
            max_probabilities = probabilities.max(axis=1)
            # Create results dataframe
            results_df = user_data.copy()
            results_df['Predicted Class'] = [get_class_name(pred) for pred in predictions]
            results_df['Prediction Probability'] = max_probabilities
            # Display results with styling
            st.subheader("Prediction Results")
            st.dataframe(
                results_df.style.apply(style_predictions, axis=1),
                width='stretch'
            )
            # Create tabs for visualizations
            st.subheader("Model Visualizations")
            model_filename = model_choice.lower().replace(' ', '_')


            # Tab Creation for the visualizations
            # Used ai with helpformatting the tabs 
            tab1, tab2, tab3, tab4 = st.tabs([
                "Feature Importance",
                "Confusion Matrix",
                "Classification Report",
                "Model Comparison"
            ])



            with tab1:
                st.write(f"**Feature Importance - {model_choice}**")
                feature_img_path = f'images/feature_importance_{model_filename}.png'
                st.image(feature_img_path, width=600)

            with tab2:
                st.write(f"**Confusion Matrix - {model_choice} (Validation Data)**")
                confusion_img_path = f'images/confusion_matrix_{model_filename}.png'
                st.image(confusion_img_path, width=500)

            with tab3:
                st.write(f"**Classification Report - {model_choice} (Validation Data)**")
                y_pred_val = selected_model.predict(X_test)
                report = classification_report(y_test, y_pred_val,
                                              target_names=['Normal', 'Suspect', 'Pathological'])
                st.text(report)

            with tab4:
                st.write("**Model Performance Comparison**")
                comparison_img_path = 'images/model_comparison.png'
                st.image(comparison_img_path, width=700)

                st.write("**Confusion Matrices - All Models**")
                all_cm_path = 'images/confusion_matrices_all.png'
                st.image(all_cm_path, width=700)

            # Show metrics if true labels exist in user data
            if 'fetal_health' in user_data.columns:
                st.subheader("User Data Performance Metrics")
                y_user_true = user_data['fetal_health']

                # Classification Report
                st.write("**Classification Report - User Data**")
                report_user = classification_report(y_user_true, predictions,
                                                       target_names=['Normal', 'Suspect', 'Pathological'])
                st.text(report_user)

    else:
        st.info("Please upload a CSV file in the sidebar to get predictions and view model visualizations.")


if __name__ == "__main__":
    main()
