
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="5G Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

# Load trained model
model = joblib.load("models/random_forest_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
# Sidebar information
st.sidebar.title("🛡️ 5G IDS")

st.sidebar.write("Machine Learning Based Network Security")

st.sidebar.divider()

st.sidebar.subheader("Project Details")

st.sidebar.write("Dataset: 5G-NIDD")

st.sidebar.write("Main Algorithm: Random Forest")

st.sidebar.write("Other Algorithm: Decision Tree")

st.sidebar.write("Detection: Benign / Malicious")
# Heading
st.title("🛡️ 5G Intrusion Detection System")

st.write(
    "Machine Learning Based Detection of Unusual Traffic in a 5G Network"
)

st.info(
    "Upload a network traffic CSV file to classify records as Benign or Malicious."
)

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Uploaded Dataset")
        st.write("Number of records:", len(data))
        st.dataframe(data.head())

        # Prepare features
        X = data.drop(
            columns=[
                "Label",
                "Attack Type",
                "Attack Tool",
                "Unnamed: 0",
                "Seq"
            ],
            errors="ignore"
        )

        X = X.select_dtypes(include=["number"])
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.reindex(columns=feature_columns)

        # Predict
        predictions = model.predict(X)

        results = data.copy()
        results["Prediction"] = predictions

        # Count results
        benign_count = int((predictions == "Benign").sum())
        malicious_count = int((predictions == "Malicious").sum())

        # Detection results
        st.subheader("Detection Results")

        col1, col2 = st.columns(2)
        col1.metric("Benign Records", benign_count)
        col2.metric("Malicious Records", malicious_count)

        st.dataframe(results)

        # Bar chart
        st.subheader("Traffic Distribution")

        chart_data = pd.DataFrame({
            "Traffic Type": ["Benign", "Malicious"],
            "Records": [benign_count, malicious_count]
        })

        st.bar_chart(
            chart_data.set_index("Traffic Type")
        )

        # Pie chart
        st.subheader("Traffic Percentage")

        st.vega_lite_chart(
            chart_data,
            {
                "mark": {
                    "type": "arc",
                    "innerRadius": 0
                },
                "encoding": {
                    "theta": {
                        "field": "Records",
                        "type": "quantitative"
                    },
                    "color": {
                        "field": "Traffic Type",
                        "type": "nominal"
                    }
                }
            }
        )

        # Summary
        st.subheader("Detection Summary")
        st.write("Total records analyzed:", len(predictions))

        # Download
        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Detection Results",
            data=csv,
            file_name="5g_detection_results.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Unable to process the file: {e}")

else:
    st.warning("Please upload a CSV file to begin detection.")
st.subheader("Model Confusion Matrix")

st.image(
    "models/confusion_matrix.png",
    caption="Random Forest Model - Confusion Matrix",
    use_container_width=True
)
st.caption(
    "Educational offline demonstration using a trained "
    "5G network traffic dataset. It does not monitor a live 5G network."
)
st.divider()

st.subheader("About the Project")

st.write("""
This project uses Machine Learning to identify unusual
traffic patterns in a 5G network dataset.

Algorithms used:
- Decision Tree
- Random Forest

Technologies used:
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib

The Random Forest model classifies network traffic
as Benign or Malicious.

This is an offline dataset-based demonstration.
""")
