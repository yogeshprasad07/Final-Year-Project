
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# ---------------- PROJECT PATHS ----------------

ROOT_DIR = Path(__file__).resolve().parent

MODEL_PATH = ROOT_DIR / "models" / "mobilenetv2_multiplant_final.keras"
CLASS_PATH = ROOT_DIR / "outputs" / "class_indices.json"

OUTPUT_DIR = ROOT_DIR / "outputs"

IMAGE_SIZE = (224, 224)
LOW_CONFIDENCE_THRESHOLD = 0.60


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Multi-Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)


# ---------------- MODEL METRICS ----------------

MODEL_METRICS = {
    "Test Accuracy": "96.77%",
    "Macro Precision": "96.23%",
    "Macro Recall": "95.79%",
    "Macro F1-score": "95.86%",
    "Weighted Precision": "96.96%",
    "Weighted Recall": "96.77%",
    "Weighted F1-score": "96.76%"
}


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_class_mapping():

    if not CLASS_PATH.exists():
        raise FileNotFoundError(
            f"Class mapping not found: {CLASS_PATH}"
        )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    return {
        int(index): class_name
        for class_name, index in mapping.items()
    }


# ---------------- IMAGE PREPROCESSING ----------------

def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    return np.expand_dims(
        image_array,
        axis=0
    )


# ---------------- CLASS NAME FORMATTING ----------------

def format_class_name(class_name):

    plant, condition = class_name.split("___", 1)

    plant_names = {
        "Corn_(maize)": "Corn",
        "Pepper,_bell": "Bell Pepper",
        "Orange": "Orange",
        "Tomato": "Tomato",
        "Apple": "Apple",
        "Blueberry": "Blueberry",
        "Grape": "Grape",
        "Peach": "Peach",
        "Potato": "Potato",
        "Raspberry": "Raspberry",
        "Soybean": "Soybean",
        "Squash": "Squash"
    }

    plant_display = plant_names.get(
        plant,
        plant.replace("_", " ").replace(",", "")
    )

    condition = condition.rstrip("_")
    condition = condition.replace("_", " ")
    condition = condition.replace("  ", " ")

    condition_names = {
        "healthy": "Healthy",
        "Haunglongbing (Citrus greening)": (
            "Huanglongbing (Citrus greening)"
        ),
        "Two-spotted spider mite": (
            "Spider Mites (Two-Spotted Spider Mite)"
        )
    }

    condition_display = condition_names.get(
        condition,
        condition
    )

    return plant_display, condition_display


# ---------------- PREDICTION ----------------

def predict_image(image, model, class_mapping):

    image_array = prepare_image(image)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    if len(predictions) != len(class_mapping):
        raise ValueError(
            "The model output count does not match "
            "the class mapping."
        )

    top_indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in top_indices:

        class_name = class_mapping[int(index)]
        confidence = float(predictions[index])

        plant, condition = format_class_name(class_name)

        results.append({
            "class_name": class_name,
            "plant": plant,
            "condition": condition,
            "confidence": confidence
        })

    return results


# ---------------- ANALYTICS SECTION ----------------

def display_metric_cards():

    st.subheader("Overall Model Performance")

    metric_names = list(MODEL_METRICS.keys())

    first_row = st.columns(4)

    for column, metric_name in zip(
        first_row,
        metric_names[:4]
    ):
        with column:
            st.metric(
                metric_name,
                MODEL_METRICS[metric_name]
            )

    second_row = st.columns(3)

    for column, metric_name in zip(
        second_row,
        metric_names[4:]
    ):
        with column:
            st.metric(
                metric_name,
                MODEL_METRICS[metric_name]
            )


def display_chart(title, filename, caption=None):

    chart_path = OUTPUT_DIR / filename

    st.markdown(f"### {title}")

    if chart_path.exists():

        st.image(
            str(chart_path),
            use_container_width=True
        )

        if caption:
            st.caption(caption)

    else:

        st.warning(
            f"Graph not found: outputs/{filename}"
        )


def display_analytics():

    st.header("📊 Model Performance & Analytics")

    st.write(
        "This section presents the evaluation results of the "
        "final MobileNetV2 model using the held-out test dataset."
    )

    st.caption(
        "Final V2 evaluation | 7,626 test images | 34 classification classes"
    )

    st.divider()

    # Performance metrics

    display_metric_cards()

    st.divider()

    # Training graphs

    st.subheader("Training Analysis")

    col1, col2 = st.columns(2)

    with col1:
        display_chart(
            "Training Accuracy",
            "training_accuracy_v2.png",
            "Accuracy recorded during model training."
        )

    with col2:
        display_chart(
            "Training Loss",
            "training_loss_v2.png",
            "Loss recorded during model training."
        )

    st.divider()

    # Classification graphs

    st.subheader("Classification Analysis")

    display_chart(
        "Confusion Matrix",
        "confusion_matrix_v2.png",
        "Shows the relationship between actual and predicted classes."
    )

    col3, col4 = st.columns(2)

    with col3:
        display_chart(
            "Class-wise F1 Scores",
            "class_f1_scores_v2.png",
            "F1-score comparison across the 34 classification classes."
        )

    with col4:
        display_chart(
            "Class-wise Precision, Recall and F1-score",
            "class_metrics_v2.png",
            "Comparison of precision, recall and F1-score for each class."
        )

    st.divider()

    # Evaluation explanation

    st.subheader("Understanding the Evaluation Metrics")

    st.markdown("""
    - **Accuracy:** Percentage of all test images classified correctly.
    - **Precision:** Measures how many predicted class labels were correct.
    - **Recall:** Measures how many actual class images were correctly identified.
    - **F1-score:** Harmonic mean of precision and recall.
    - **Macro Average:** Gives equal importance to every class.
    - **Weighted Average:** Considers the number of test images in each class.
    """)

    st.info(
        "The reported results are based on the PlantVillage test dataset. "
        "Performance on real-world photographs may differ because of "
        "lighting, backgrounds, image quality and other field conditions."
    )


# ---------------- ABOUT MODEL SECTION ----------------

def display_about():

    st.header("🌱 About the Project")

    st.write(
        "Multi-Plant Disease Detection is an image classification "
        "application developed using deep learning and transfer learning."
    )

    st.subheader("Project Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Model Architecture:** MobileNetV2")
        st.write("**Pre-trained Weights:** ImageNet")
        st.write("**Input Image Size:** 224 × 224 RGB")
        st.write("**Classification Classes:** 34")

    with col2:
        st.write("**Plant Species:** 12")
        st.write("**Dataset:** PlantVillage")
        st.write("**Training Framework:** TensorFlow / Keras")
        st.write("**Application Framework:** Streamlit")

    st.divider()

    st.subheader("Supported Plant Species")

    plants = [
        "Apple",
        "Blueberry",
        "Corn",
        "Grape",
        "Orange",
        "Peach",
        "Bell Pepper",
        "Potato",
        "Raspberry",
        "Soybean",
        "Squash",
        "Tomato"
    ]

    st.write(", ".join(plants))

    st.divider()

    st.subheader("Important Dataset Limitation")

    st.write(
        "The dataset does not contain both healthy and diseased "
        "examples for every plant species. Blueberry, Raspberry and "
        "Soybean have only healthy examples, while Orange and Squash "
        "have only diseased examples. Therefore, the model cannot "
        "reliably distinguish healthy from diseased conditions for "
        "those species."
    )

    st.warning(
        "This application is an academic image classification system. "
        "Its predictions should not be treated as confirmed plant "
        "disease diagnoses."
    )


# ---------------- PAGE HEADER ----------------

st.title("🌿 Multi-Plant Disease Detection")

st.write(
    "Upload a plant leaf image or capture one using your camera "
    "to identify its predicted plant condition."
)

st.caption(
    "Powered by MobileNetV2 | PlantVillage Dataset | 12 Plant Species | 34 Classes"
)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("About the Model")

    st.write("**Architecture:** MobileNetV2")
    st.write("**Input size:** 224 × 224")
    st.write("**Plant species:** 12")
    st.write("**Classification classes:** 34")
    st.write("**Test accuracy:** 96.77%")
    st.write("**Macro F1-score:** 95.86%")

    st.divider()

    st.caption(
        "This application provides experimental image "
        "classification predictions, not confirmed diagnoses."
    )


# ---------------- APPLICATION TABS ----------------

prediction_tab, analytics_tab, about_tab = st.tabs([
    "🔍 Disease Detection",
    "📊 Model Performance & Analytics",
    "ℹ️ About Project"
])


# ==================================================
# TAB 1: DISEASE DETECTION
# ==================================================

with prediction_tab:

    st.subheader("Upload or Capture a Leaf Image")

    input_method = st.radio(
        "Choose image input method",
        ["Upload Image", "Use Camera"],
        horizontal=True
    )

    image = None

    if input_method == "Upload Image":

        uploaded_file = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png"],
            key="upload_leaf"
        )

        if uploaded_file is not None:

            try:
                image = Image.open(
                    uploaded_file
                ).convert("RGB")

            except Exception:
                st.error(
                    "Unable to read this image. Please upload another."
                )

    else:

        camera_image = st.camera_input(
            "Take a photograph of a leaf"
        )

        if camera_image is not None:

            try:
                image = Image.open(
                    camera_image
                ).convert("RGB")

            except Exception:
                st.error(
                    "Unable to read the camera image."
                )

    if image is not None:

        st.subheader("Image Preview")

        st.image(
            image,
            caption="Selected plant leaf image",
            width=450
        )

        if st.button(
            "Analyze Plant Image",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyzing the leaf image..."):

                    model = load_model()
                    class_mapping = load_class_mapping()

                    results = predict_image(
                        image,
                        model,
                        class_mapping
                    )

                best_result = results[0]

                st.session_state["prediction_results"] = results

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # Display prediction results

    if "prediction_results" in st.session_state:

        results = st.session_state["prediction_results"]
        best_result = results[0]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Plant",
                best_result["plant"]
            )

        with col2:

            st.metric(
                "Model Confidence",
                f"{best_result['confidence'] * 100:.2f}%"
            )

        st.markdown("### Predicted Condition")

        if best_result["condition"].lower() == "healthy":

            st.success(
                f"Predicted condition: {best_result['condition']}"
            )

        else:

            st.warning(
                f"Predicted condition: {best_result['condition']}"
            )

        if best_result["confidence"] < LOW_CONFIDENCE_THRESHOLD:

            st.warning(
                "The model has relatively low confidence in this "
                "prediction. Try a clearer leaf image."
            )

        st.divider()

        st.subheader("Top 3 Predictions")

        for rank, result in enumerate(results, start=1):

            st.write(
                f"**{rank}. {result['plant']} — "
                f"{result['condition']}**"
            )

            st.progress(
                result["confidence"]
            )

            st.caption(
                f"Model score: {result['confidence'] * 100:.2f}%"
            )

        st.info(
            "Confidence represents the model's softmax score. "
            "It is not a calibrated probability or a measure of "
            "diagnostic certainty."
        )

    else:

        st.info(
            "Please upload a leaf image or capture one using your camera."
        )


# ==================================================
# TAB 2: MODEL PERFORMANCE AND ANALYTICS
# ==================================================

with analytics_tab:

    display_analytics()


# ==================================================
# TAB 3: ABOUT PROJECT
# ==================================================

with about_tab:

    display_about()


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Multi-Plant Disease Detection | Academic AIML Project | "
    "MobileNetV2 Deep Learning Model"
)
