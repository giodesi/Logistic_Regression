import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Logistic Regression Analysis Tool",
    page_icon="📊",
    layout="wide"
)

# Initialize session state for model persistence
if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'standardize_option' not in st.session_state:
    st.session_state.standardize_option = True
if 'show_training_results' not in st.session_state:
    st.session_state.show_training_results = False
if 'training_data' not in st.session_state:
    st.session_state.training_data = {}
if 'show_prediction_results' not in st.session_state:
    st.session_state.show_prediction_results = False
if 'prediction_data' not in st.session_state:
    st.session_state.prediction_data = {}


# Function to reset application
def reset_application():
    """Reset all session state variables to initial state"""
    # Clear all session state
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


# Title and description
st.title("📊 Logistic Regression Analysis Tool")
st.markdown("""
This application performs binary classification using Logistic Regression. Upload your training data, 
select features and target, train the model, and make predictions on new data.
""")

# Sidebar for file upload and configuration
with st.sidebar:
    st.header("📁 Data Upload")
    st.info("Upload your training dataset to build the model, or use a trained model to make predictions on new data.")

    data_type = st.radio(
        "Select Data Type:",
        ["Training Data", "New Data for Prediction"],
        help="Choose 'Training Data' to build a new model, or 'New Data for Prediction' to use an existing model"
    )

    # Make upload requirements clear based on mode
    if data_type == "Training Data":
        st.markdown("### 📤 Upload Training Dataset")
        uploaded_file = st.file_uploader(
            "Choose a CSV file for training",
            type="csv",
            key="training_file_uploader",
            help="Upload your training dataset with features and target variable"
        )
    else:
        st.markdown("### ⚠️ Required: Upload New Dataset")
        if st.session_state.trained_model is None:
            st.error("❌ No model trained yet! Train a model first.")
            uploaded_file = None
        else:
            st.warning(f"**Required features:** {', '.join(st.session_state.feature_names)}")
            uploaded_file = st.file_uploader(
                "Choose a CSV file for prediction",
                type="csv",
                key="prediction_file_uploader",
                help=f"Must contain these columns: {', '.join(st.session_state.feature_names)}"
            )

    if uploaded_file is not None:
        st.success("File uploaded successfully!")

    # Reset button at the bottom of sidebar
    st.markdown("---")
    st.markdown("#### 🔄 Start Over")
    if st.button("Reset Application", type="secondary", use_container_width=True,
                 help="Clear all data and return to initial state"):
        reset_application()

# Main application logic
if uploaded_file is not None:
    # Load data
    df = pd.read_csv(uploaded_file)

    if data_type == "Training Data":
        # Training mode
        st.header("🎓 Training Mode")
        st.markdown("Build and evaluate a new logistic regression model using your training data.")

        # Display basic information
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Number of Rows", df.shape[0])
        with col2:
            st.metric("Number of Columns", df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())

        # Data preview
        with st.expander("📋 Data Preview", expanded=True):
            st.markdown("First 10 rows of your dataset:")
            st.dataframe(df.head(10))

        # Data information
        with st.expander("ℹ️ Data Information"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Data Types:**")
                dtype_df = pd.DataFrame({
                    'Column': df.columns,
                    'Type': [str(dtype) for dtype in df.dtypes]
                })
                st.dataframe(dtype_df)
            with col2:
                st.write("**Basic Statistics:**")
                st.dataframe(df.describe())

        st.markdown("---")

        # Feature and Target Selection
        st.header("🎯 Feature and Target Selection")
        st.markdown("Select the columns to use as input features (X) and the target variable to predict (y).")

        col1, col2 = st.columns(2)

        with col1:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            if not numeric_cols:
                st.error("No numeric columns found in the dataset!")
                st.stop()

            features = st.multiselect(
                "Select Features (X)",
                numeric_cols,
                default=numeric_cols[:-1] if len(numeric_cols) > 1 else numeric_cols,
                help="Select the independent variables (predictors) for your model"
            )

        with col2:
            target = st.selectbox(
                "Select Target Variable (y)",
                [col for col in numeric_cols if col not in features],
                help="Select the dependent variable to predict (should be binary: 0/1)"
            )

        if features and target:
            # Model Configuration
            st.markdown("---")
            st.header("⚙️ Model Configuration")
            st.markdown("Configure the training parameters for your model.")

            col1, col2, col3 = st.columns(3)

            with col1:
                test_size = st.slider(
                    "Test Set Size",
                    min_value=0.1,
                    max_value=0.5,
                    value=0.2,
                    step=0.05,
                    help="Percentage of data to use for testing (e.g., 0.2 = 20%)"
                )

            with col2:
                random_state = st.number_input(
                    "Random State",
                    min_value=0,
                    max_value=100,
                    value=4,  # Changed from 42 to 4 to match notebook
                    help="Seed for random number generation (ensures reproducibility)"
                )

            with col3:
                standardize = st.checkbox(
                    "Standardize Features",
                    value=True,
                    help="Scale features to have mean=0 and std=1 (recommended for logistic regression)"
                )

            # Train Model Button (Advanced parameters removed as they weren't in the notebook)
            if st.button("🚀 Train Model", type="primary"):
                with st.spinner("Training model..."):
                    try:
                        # Prepare data
                        X = df[features].values
                        y = df[target].values.astype(int)

                        # Handle missing values
                        if np.isnan(X).any() or np.isnan(y).any():
                            st.warning("Missing values detected. Dropping rows with missing values...")
                            mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
                            X = X[mask]
                            y = y[mask]

                        # Standardize features if selected
                        if standardize:
                            scaler = StandardScaler()
                            X_scaled = scaler.fit_transform(X)
                            st.session_state.scaler = scaler
                        else:
                            X_scaled = X
                            st.session_state.scaler = None

                        # Split data
                        X_train, X_test, y_train, y_test = train_test_split(
                            X_scaled, y, test_size=test_size, random_state=int(random_state)
                        )

                        # Train model (using defaults like in the notebook)
                        lr_model = LogisticRegression()
                        lr_model.fit(X_train, y_train)

                        # Save everything to session state
                        st.session_state.trained_model = lr_model
                        st.session_state.feature_names = features
                        st.session_state.standardize_option = standardize
                        st.session_state.show_training_results = True

                        # Save training results data
                        y_pred = lr_model.predict(X_test)
                        y_pred_proba = lr_model.predict_proba(X_test)

                        st.session_state.training_data = {
                            'X_train': X_train,
                            'X_test': X_test,
                            'y_train': y_train,
                            'y_test': y_test,
                            'y_pred': y_pred,
                            'y_pred_proba': y_pred_proba,
                            'features': features,
                            'scaler': scaler if standardize else None,
                            'accuracy': accuracy_score(y_test, y_pred),
                            'logloss': log_loss(y_test, y_pred_proba)
                        }

                        st.success("✅ Model trained successfully!")

                    except Exception as e:
                        st.error(f"Error training model: {str(e)}")
                        st.session_state.show_training_results = False

            # Display results if available
            if st.session_state.show_training_results and st.session_state.training_data:
                data = st.session_state.training_data

                # Results Section
                st.markdown("---")
                st.header("📈 Results")

                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{data['accuracy']:.4f}")
                with col2:
                    st.metric("Log Loss", f"{data['logloss']:.4f}")
                with col3:
                    st.metric("Training Samples", len(data['X_train']))
                with col4:
                    st.metric("Testing Samples", len(data['X_test']))

                # Create tabs for different visualizations
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "📊 Feature Coefficients",
                    "🎯 Confusion Matrix",
                    "📋 Classification Report",
                    "📈 Prediction Probabilities",
                    "🔍 Sample Predictions"
                ])

                with tab1:
                    st.markdown("**Feature importance in the model:**")
                    st.caption(
                        "Positive coefficients increase the probability of class 1, negative coefficients decrease it.")

                    # Feature coefficients plot
                    fig, ax = plt.subplots(figsize=(8, 4))
                    coefficients = pd.Series(st.session_state.trained_model.coef_[0], index=data['features'])
                    coefficients_sorted = coefficients.sort_values()
                    coefficients_sorted.plot(kind='barh', ax=ax, color='steelblue')
                    ax.set_xlabel('Coefficient Value')
                    ax.set_title('Feature Coefficients in Logistic Regression Model')
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)

                    # Display coefficient values
                    st.write("**Coefficient Values:**")
                    coef_df = pd.DataFrame({
                        'Feature': data['features'],
                        'Coefficient': st.session_state.trained_model.coef_[0]
                    }).sort_values('Coefficient', ascending=False)
                    st.dataframe(coef_df)

                with tab2:
                    st.markdown("**Model performance on test set:**")
                    st.caption("Shows how many predictions were correct (diagonal) vs incorrect (off-diagonal).")

                    # Confusion Matrix
                    cm = confusion_matrix(data['y_test'], data['y_pred'])
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    ax.set_title('Confusion Matrix')
                    plt.tight_layout()
                    st.pyplot(fig)

                    st.info(f"""
                    **Interpretation:**
                    - True Negatives: {cm[0, 0]} (Correctly predicted as Class 0)
                    - False Positives: {cm[0, 1]} (Incorrectly predicted as Class 1)
                    - False Negatives: {cm[1, 0]} (Incorrectly predicted as Class 0)
                    - True Positives: {cm[1, 1]} (Correctly predicted as Class 1)
                    """)

                with tab3:
                    st.markdown("**Detailed performance metrics:**")
                    st.caption(
                        "Precision: accuracy of positive predictions. Recall: percentage of actual positives identified.")

                    report = classification_report(data['y_test'], data['y_pred'], output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df.style.format("{:.3f}"))

                with tab4:
                    st.markdown("**Distribution of prediction confidence:**")
                    st.caption("Shows how confident the model is in its predictions.")

                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

                    ax1.hist(data['y_pred_proba'][:, 1], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
                    ax1.set_xlabel('Predicted Probability (Class 1)')
                    ax1.set_ylabel('Frequency')
                    ax1.set_title('Distribution of Predicted Probabilities')
                    ax1.grid(True, alpha=0.3)

                    for actual_class in np.unique(data['y_test']):
                        mask = data['y_test'] == actual_class
                        ax2.hist(data['y_pred_proba'][mask, 1], bins=20, alpha=0.5,
                                 label=f'Actual Class {actual_class}')
                    ax2.set_xlabel('Predicted Probability (Class 1)')
                    ax2.set_ylabel('Frequency')
                    ax2.set_title('Predicted Probabilities by Actual Class')
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)

                with tab5:
                    st.markdown("**Sample predictions from test set:**")
                    st.caption("Shows actual vs predicted values with all feature values for reference.")

                    sample_size = min(20, len(data['X_test']))
                    sample_df = pd.DataFrame()

                    for i, feature in enumerate(data['features']):
                        if data['scaler'] is not None:
                            original_values = data['scaler'].inverse_transform(data['X_test'][:sample_size])
                            sample_df[feature] = original_values[:, i]
                        else:
                            sample_df[feature] = data['X_test'][:sample_size, i]

                    sample_df['Actual'] = data['y_test'][:sample_size]
                    sample_df['Predicted'] = data['y_pred'][:sample_size]
                    sample_df['Prob_Class_0'] = data['y_pred_proba'][:sample_size, 0]
                    sample_df['Prob_Class_1'] = data['y_pred_proba'][:sample_size, 1]

                    st.dataframe(sample_df)

                # Model Export Option
                st.markdown("---")
                st.header("💾 Export Options")

                col1, col2 = st.columns(2)
                with col1:
                    # Create complete predictions dataframe with rounded values
                    predictions_df = pd.DataFrame()

                    for i, feature in enumerate(data['features']):
                        if data['scaler'] is not None:
                            original_values = data['scaler'].inverse_transform(data['X_test'])
                            predictions_df[feature] = np.round(original_values[:, i], 4)
                        else:
                            predictions_df[feature] = np.round(data['X_test'][:, i], 4)

                    predictions_df['Actual'] = data['y_test']
                    predictions_df['Predicted'] = data['y_pred']
                    predictions_df['Probability_Class_0'] = np.round(data['y_pred_proba'][:, 0], 4)
                    predictions_df['Probability_Class_1'] = np.round(data['y_pred_proba'][:, 1], 4)

                    csv = predictions_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Complete Predictions (CSV)",
                        data=csv,
                        file_name="complete_predictions.csv",
                        mime="text/csv",
                        help="Download all test set predictions with feature values"
                    )

                with col2:
                    coef_export_df = pd.DataFrame({
                        'Feature': data['features'],
                        'Coefficient': np.round(st.session_state.trained_model.coef_[0], 4)
                    })
                    coef_export_df.loc[0, 'Intercept'] = np.round(st.session_state.trained_model.intercept_[0], 4)

                    csv_coef = coef_export_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Model Coefficients (CSV)",
                        data=csv_coef,
                        file_name="model_coefficients.csv",
                        mime="text/csv",
                        help="Download the trained model's coefficients"
                    )

        else:
            st.warning("Please select both features and target variable to proceed.")

    else:  # New Data for Prediction
        st.header("🔮 Prediction Mode")

        if st.session_state.trained_model is None:
            st.error("❌ No trained model found!")
            st.warning("Please switch to 'Training Data' mode and train a model first.")
            st.stop()

        st.success("✅ Model loaded and ready for predictions!")
        st.markdown("Make predictions on new data using the previously trained model.")

        # Display model information
        st.info("### 📌 Model Requirements")
        st.write(f"**Required Features:** `{', '.join(st.session_state.feature_names)}`")
        st.write(f"**Standardization:** {'✅ Enabled' if st.session_state.standardize_option else '❌ Disabled'}")
        st.write("**Note:** Your uploaded file must contain all the required features with exact column names.")

        # Check if uploaded data has required features
        missing_features = [f for f in st.session_state.feature_names if f not in df.columns]

        if missing_features:
            st.error(f"❌ Missing required features: {', '.join(missing_features)}")
            st.warning("The uploaded file must contain all the features used during training.")
            with st.expander("📋 View uploaded data columns"):
                st.write("**Available columns:**", list(df.columns))
            st.stop()

        st.success("✅ All required features found in the uploaded data!")

        # Data preview
        with st.expander("📋 Data Preview", expanded=True):
            st.dataframe(df.head(10))

        # Make predictions button
        if st.button("🎯 Make Predictions", type="primary"):
            with st.spinner("Making predictions..."):
                try:
                    # Prepare data
                    X_new = df[st.session_state.feature_names].values

                    # Handle missing values
                    if np.isnan(X_new).any():
                        st.warning("Missing values detected. Dropping rows with missing values...")
                        mask = ~np.isnan(X_new).any(axis=1)
                        X_new = X_new[mask]
                        df_clean = df[mask].reset_index(drop=True)
                    else:
                        df_clean = df.copy()

                    # Standardize if needed
                    if st.session_state.scaler is not None:
                        X_new_scaled = st.session_state.scaler.transform(X_new)
                    else:
                        X_new_scaled = X_new

                    # Make predictions
                    predictions = st.session_state.trained_model.predict(X_new_scaled)
                    probabilities = st.session_state.trained_model.predict_proba(X_new_scaled)

                    # Save to session state
                    st.session_state.show_prediction_results = True
                    st.session_state.prediction_data = {
                        'df_clean': df_clean,
                        'predictions': predictions,
                        'probabilities': probabilities
                    }

                    st.success("✅ Predictions completed successfully!")

                except Exception as e:
                    st.error(f"Error making predictions: {str(e)}")
                    st.session_state.show_prediction_results = False

        # Display prediction results if available
        if st.session_state.show_prediction_results and st.session_state.prediction_data:
            pred_data = st.session_state.prediction_data

            st.markdown("---")
            st.header("📊 Prediction Results")

            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Predictions", len(pred_data['predictions']))
            with col2:
                st.metric("Predicted as Class 0", sum(pred_data['predictions'] == 0))
            with col3:
                st.metric("Predicted as Class 1", sum(pred_data['predictions'] == 1))

            # Create results dataframe with rounded values
            results_df = pred_data['df_clean'].copy()

            # Round numeric columns
            for col in results_df.select_dtypes(include=[np.number]).columns:
                results_df[col] = np.round(results_df[col], 4)

            results_df['Predicted_Class'] = pred_data['predictions']
            results_df['Probability_Class_0'] = np.round(pred_data['probabilities'][:, 0], 4)
            results_df['Probability_Class_1'] = np.round(pred_data['probabilities'][:, 1], 4)

            # Display results
            st.write("**Predictions with Original Data:**")
            st.dataframe(results_df)

            # Distribution of predictions
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

            # Pie chart of predictions
            prediction_counts = pd.Series(pred_data['predictions']).value_counts()
            ax1.pie(prediction_counts.values, labels=[f'Class {i}' for i in prediction_counts.index],
                    autopct='%1.1f%%', startangle=90)
            ax1.set_title('Distribution of Predictions')

            # Histogram of probabilities
            ax2.hist(pred_data['probabilities'][:, 1], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            ax2.set_xlabel('Predicted Probability (Class 1)')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Confidence Distribution')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig)

            # Download predictions
            st.markdown("---")
            st.header("💾 Download Predictions")

            csv = results_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions with All Data (CSV)",
                data=csv,
                file_name="new_predictions_complete.csv",
                mime="text/csv",
                help="Download predictions along with all original data"
            )

elif data_type == "New Data for Prediction" and st.session_state.trained_model is not None:
    # Show clear instructions when model is trained but no data uploaded
    st.warning("### ⚠️ Please Upload New Data for Predictions")
    st.write("### 📌 Model is Ready - Upload Required")
    st.write(f"**Required Features:** `{', '.join(st.session_state.feature_names)}`")
    st.write("Upload a CSV file containing these exact column names to make predictions.")
else:
    # Display instructions when no file is uploaded
    st.info("👈 Please upload a CSV file using the sidebar to begin.")

    # Instructions section
    with st.expander("📚 How to Use This Application", expanded=True):
        st.markdown("""
        ### **Step 1: Train a Model**
        1. Select **'Training Data'** in the sidebar
        2. Upload your CSV file with training data
        3. Select features (independent variables) and target (dependent variable)
        4. Configure model parameters (optional)
        5. Click **'Train Model'** to build the model
        6. Explore results across different tabs
        7. Download model coefficients or predictions

        ### **Step 2: Make Predictions on New Data**
        1. Select **'New Data for Prediction'** in the sidebar
        2. Upload a CSV file with new data (must contain same features as training)
        3. Click **'Make Predictions'** to get results
        4. Download complete predictions with all data

        ### **Step 3: Reset Application**
        - Click the **'Reset Application'** button at the bottom of the sidebar to clear all data and start fresh

        ### **Requirements:**
        - CSV files with numeric columns
        - Binary target variable (0/1) for classification
        - Consistent feature names between training and prediction datasets
        """)

    # Example dataset info
    with st.expander("📊 Example Dataset Format"):
        example_df = pd.DataFrame({
            'age': [25, 35, 45, 55, 28],
            'income': [30000, 45000, 60000, 75000, 35000],
            'credit_score': [650, 720, 680, 790, 700],
            'loan_amount': [5000, 10000, 15000, 8000, 12000],
            'approved': [0, 1, 0, 1, 1]  # Binary target
        })
        st.dataframe(example_df)
        st.caption("Example: Loan approval dataset with 'approved' as the binary target variable.")

    # Understanding results
    with st.expander("📖 Understanding the Results"):
        st.markdown("""
        ### **Metrics Explained:**
        - **Accuracy**: Percentage of correct predictions (higher is better)
        - **Log Loss**: Measures prediction confidence (lower is better)
        - **Precision**: Of all positive predictions, how many were correct?
        - **Recall**: Of all actual positives, how many were identified?
        - **F1-Score**: Harmonic mean of precision and recall

        ### **Visualizations:**
        - **Feature Coefficients**: Shows impact of each feature on predictions
        - **Confusion Matrix**: Compares actual vs predicted classifications
        - **Probability Distribution**: Shows model confidence in predictions

        ### **Interpretation Tips:**
        - Positive coefficients increase probability of Class 1
        - Negative coefficients decrease probability of Class 1
        - Coefficients closer to 0 have less impact
        - High probability values (>0.8 or <0.2) indicate confident predictions
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
    <p>Logistic Regression Analysis Tool | Built with Streamlit and scikit-learn</p>
    </div>
    """,
    unsafe_allow_html=True
)