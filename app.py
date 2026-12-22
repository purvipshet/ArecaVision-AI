
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="ArecaVision AI | Smart Agriculture",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ---------------- LANGUAGE SELECTION ----------------

language = st.sidebar.selectbox(
    "🌐 Select Language / ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ",
    ["English", "ಕನ್ನಡ"]
)
# ---------------- MODEL INFORMATION ----------------

MODEL_PATH = Path(__file__).parent / "Arecanut_Disease_Model.keras"

CLASS_NAMES = [
    "Bud Borer",
    "Healthy Foot",
    "Healthy Leaf",
    "Healthy Nut",
    "Healthy Trunk",
    "Mahali / Koleroga",
    "Stem Cracking",
    "Stem Bleeding",
    "Yellow Leaf Disease"
]

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background: #101d19;
    color: #f3f5ed;
}

[data-testid="stSidebar"] {
    background: #172b23;
    border-right: 1px solid #345443;
}

[data-testid="stSidebar"] * {
    color: #f3f5ed !important;
}

h1, h2, h3 {
    color: #f2f5e9 !important;
    font-weight: 750 !important;
}

p, label, li, .stMarkdown {
    color: #d5e0d6;
    font-size: 16px;
}

.hero {
    background: linear-gradient(120deg, #1b4533, #245c42);
    padding: 38px;
    border-radius: 18px;
    border: 1px solid #47795c;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 39px !important;
    margin-bottom: 10px;
}

.hero p {
    color: #e1eee2 !important;
    font-size: 17px;
}

.section-card {
    background: #1c3027;
    border: 1px solid #355443;
    padding: 22px;
    border-radius: 14px;
    margin-bottom: 15px;
}

.section-card h3 {
    color: #b9e4b9 !important;
}

.section-card p {
    color: #d8e4da !important;
}

.stButton > button {
    background: #a8d5a2;
    color: #14271c !important;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 12px 22px;
}

.stButton > button:hover {
    background: #c3e8ba;
    color: #14271c !important;
}

[data-testid="stMetric"] {
    background: #1c3027;
    border: 1px solid #41634d;
    padding: 18px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: #c8ddca !important;
}

[data-testid="stMetricValue"] {
    color: #c3e8ba !important;
}

[data-testid="stFileUploader"] {
    background: #1c3027;
    padding: 18px;
    border-radius: 12px;
    border: 1px dashed #80b58b;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #41634d;
}

.footer {
    text-align: center;
    color: #a8bbaa;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("## 🌴 ARECAVISION AI")
st.sidebar.caption("INTELLIGENT AGRICULTURE PLATFORM")
st.sidebar.divider()

if language == "English":
    page = st.sidebar.radio(
        "NAVIGATION",
        [
            "Home",
            "AI Disease Detection",
            "Disease Library",
            "About Project"
        ]
    )
else:
    page = st.sidebar.radio(
        "ನ್ಯಾವಿಗೇಷನ್",
        [
            "ಮುಖಪುಟ",
            "AI ರೋಗ ಪತ್ತೆ",
            "ರೋಗಗಳ ಮಾಹಿತಿ",
            "ಯೋಜನೆಯ ಬಗ್ಗೆ"
        ]
    )
st.sidebar.divider()

if language == "English":
    st.sidebar.markdown("### PROJECT STATUS")
    st.sidebar.success("Disease classification model ready")
    st.sidebar.caption("Deep Learning | MobileNetV2")
else:
    st.sidebar.markdown("### ಯೋಜನೆಯ ಸ್ಥಿತಿ")
    st.sidebar.success("ರೋಗ ವರ್ಗೀಕರಣ ಮಾದರಿ ಸಿದ್ಧವಾಗಿದೆ")
    st.sidebar.caption("ಡೀಪ್ ಲರ್ನಿಂಗ್ | MobileNetV2")

# ---------------- HOME PAGE ----------------

if page in ["Home", "ಮುಖಪುಟ"]:

    if language == "English":
        heading = "Welcome to Smart Arecanut Analysis"
        description = (
            "An AI-powered academic project that uses "
            "deep learning to identify arecanut plant "
            "conditions from uploaded images."
        )
        subtitle = "Intelligent Arecanut Disease Detection and Plant Health Analysis"
        hero_text = "Transforming agricultural images into meaningful AI-powered insights."
        categories = "Detection Categories"
        model_label = "Deep Learning Model"
        resolution = "Image Resolution"
        explore = "Explore the Platform"
        detection_title = "AI Disease Detection"
        detection_text = (
            "Upload an arecanut image and obtain an "
            "AI-generated condition prediction with its confidence score."
        )
        library_title = "Disease Library"
        library_text = (
            "Explore the nine disease and healthy condition "
            "categories supported by the classification model."
        )
        info = "Select AI Disease Detection from the sidebar to begin analysing an image."

    else:
        heading = "ಸ್ಮಾರ್ಟ್ ಅಡಿಕೆ ವಿಶ್ಲೇಷಣೆಗೆ ಸ್ವಾಗತ"
        description = (
            "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಚಿತ್ರಗಳ ಮೂಲಕ ಅಡಿಕೆ ಗಿಡದ "
            "ಸ್ಥಿತಿಯನ್ನು ಗುರುತಿಸಲು ಡೀಪ್ ಲರ್ನಿಂಗ್ ಬಳಸುವ "
            "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಆಧಾರಿತ ಯೋಜನೆ."
        )
        subtitle = "ಅಡಿಕೆ ರೋಗ ಪತ್ತೆ ಮತ್ತು ಗಿಡದ ಆರೋಗ್ಯ ವಿಶ್ಲೇಷಣೆ"
        hero_text = "ಕೃಷಿ ಚಿತ್ರಗಳನ್ನು AI ಆಧಾರಿತ ಮಾಹಿತಿಯಾಗಿ ಪರಿವರ್ತಿಸುವುದು."
        categories = "ಪತ್ತೆ ವರ್ಗಗಳು"
        model_label = "ಡೀಪ್ ಲರ್ನಿಂಗ್ ಮಾದರಿ"
        resolution = "ಚಿತ್ರದ ಗಾತ್ರ"
        explore = "ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ ಅನ್ವೇಷಿಸಿ"
        detection_title = "AI ರೋಗ ಪತ್ತೆ"
        detection_text = (
            "ಅಡಿಕೆ ಗಿಡದ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ. "
            "AI ಮೂಲಕ ಸ್ಥಿತಿಯ ಮುನ್ಸೂಚನೆ ಮತ್ತು ವಿಶ್ವಾಸದ ಅಂಕವನ್ನು ಪಡೆಯಿರಿ."
        )
        library_title = "ರೋಗಗಳ ಮಾಹಿತಿ"
        library_text = (
            "ಮಾದರಿಯು ಗುರುತಿಸಬಲ್ಲ ಒಂಬತ್ತು ರೋಗ ಮತ್ತು "
            "ಆರೋಗ್ಯಕರ ಸ್ಥಿತಿಗಳ ಬಗ್ಗೆ ತಿಳಿಯಿರಿ."
        )
        info = "ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಬದಿಯ ಮೆನುವಿನಲ್ಲಿ AI ರೋಗ ಪತ್ತೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ."

    st.markdown(
        f"""
        <div class="hero">
            <h1>🌴 ArecaVision AI</h1>
            <p>{subtitle}</p>
            <p>{hero_text}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(f"## {heading}")
    st.write(description)

    a, b, c = st.columns(3)

    with a:
        st.metric(categories, "09")

    with b:
        st.metric(model_label, "MobileNetV2")

    with c:
        st.metric(resolution, "224 × 224")

    st.divider()

    st.markdown(f"## {explore}")

    x, y = st.columns(2)

    with x:
        st.markdown(
            f"""
            <div class="section-card">
                <h3>🔬 {detection_title}</h3>
                <p>{detection_text}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with y:
        st.markdown(
            f"""
            <div class="section-card">
                <h3>🌱 {library_title}</h3>
                <p>{library_text}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(info)

# ---------------- DETECTION PAGE ----------------

elif page in ["AI Disease Detection", "AI ರೋಗ ಪತ್ತೆ"]:

    if language == "English":
        title = "🔬 AI Disease Detection"
        description = "Upload a clear image of an arecanut plant, leaf, nut or trunk for AI classification."
        upload_label = "Choose your arecanut image"
        image_caption = "Uploaded Plant Image"
        image_info = "Image Information"
        uploaded = "Image successfully uploaded."
        analyse = "🔍 Analyse Image"
        analysing = "AI is analysing your image..."
        result_title = "✨ Analysis Result"
        identified = "IDENTIFIED CONDITION"
        result_text = "AI classification result"
        confidence_label = "Prediction Confidence"
        confidence_note = "Confidence is the model's prediction score, not a guarantee of diagnostic accuracy."
        severity_warning = "Severity assessment is not currently validated or predicted by this model. Expert-verified severity annotations are needed."
        diagnosis_note = "This result is an AI prediction, not a confirmed agricultural diagnosis."
        missing_model = "Model file not found. Check that the .keras file is beside app.py."

    else:
        title = "🔬 AI ರೋಗ ಪತ್ತೆ"
        description = "ಅಡಿಕೆ ಗಿಡ, ಎಲೆ, ಕಾಯಿ ಅಥವಾ ಕಾಂಡದ ಸ್ಪಷ್ಟ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."
        upload_label = "ಅಡಿಕೆ ಗಿಡದ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ"
        image_caption = "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಗಿಡದ ಚಿತ್ರ"
        image_info = "ಚಿತ್ರದ ಮಾಹಿತಿ"
        uploaded = "ಚಿತ್ರವನ್ನು ಯಶಸ್ವಿಯಾಗಿ ಅಪ್‌ಲೋಡ್ ಮಾಡಲಾಗಿದೆ."
        analyse = "🔍 ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಿ"
        analysing = "AI ನಿಮ್ಮ ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸುತ್ತಿದೆ..."
        result_title = "✨ ವಿಶ್ಲೇಷಣೆಯ ಫಲಿತಾಂಶ"
        identified = "ಗುರುತಿಸಲಾದ ಸ್ಥಿತಿ"
        result_text = "AI ವರ್ಗೀಕರಣದ ಫಲಿತಾಂಶ"
        confidence_label = "ಮುನ್ಸೂಚನೆಯ ವಿಶ್ವಾಸದ ಅಂಕ"
        confidence_note = "ಈ ಅಂಕವು ಮಾದರಿಯ ಮುನ್ಸೂಚನೆಯನ್ನು ಸೂಚಿಸುತ್ತದೆ. ಇದು ರೋಗ ಪತ್ತೆಯ ಖಚಿತತೆಯಲ್ಲ."
        severity_warning = "ಈ ಮಾದರಿಯು ರೋಗದ ತೀವ್ರತೆಯನ್ನು ಇನ್ನೂ ಪರಿಶೀಲಿತವಾಗಿ ಅಳೆಯುವುದಿಲ್ಲ. ಇದಕ್ಕೆ ತಜ್ಞರಿಂದ ಪರಿಶೀಲಿಸಲಾದ ಮಾಹಿತಿ ಅಗತ್ಯವಿದೆ."
        diagnosis_note = "ಇದು AI ಮುನ್ಸೂಚನೆ ಮಾತ್ರ; ಕೃಷಿ ತಜ್ಞರಿಂದ ದೃಢೀಕರಿಸಿದ ರೋಗನಿರ್ಣಯವಲ್ಲ."
        missing_model = "ಮಾದರಿ ಫೈಲ್ ಕಂಡುಬಂದಿಲ್ಲ. .keras ಫೈಲ್ app.py ಇರುವ ಫೋಲ್ಡರ್‌ನಲ್ಲಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ."

    st.markdown(f"## {title}")
    st.write(description)
    st.divider()

    uploaded_file = st.file_uploader(
        upload_label,
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1])

        with left:
            st.image(
                image,
                caption=image_caption,
                use_container_width=True
            )

        with right:
            st.markdown(f"### {image_info}")
            st.write(uploaded)
            st.write("Format:", uploaded_file.type)
            st.write("Original size:", image.size)

            detect = st.button(
                analyse,
                use_container_width=True
            )

        if detect:

            if not MODEL_PATH.exists():
                st.error(missing_model)
                st.stop()

            with st.spinner(analysing):

                model = load_model()
                resized = image.resize((224, 224))

                arr = np.array(resized).astype("float32")
                arr = arr / 255.0
                arr = np.expand_dims(arr, axis=0)

                prediction = model.predict(arr, verbose=0)[0]

                index = int(np.argmax(prediction))
                confidence = float(prediction[index] * 100)

            st.divider()
            st.markdown(f"## {result_title}")

            st.markdown(
                f"""
                <div class="section-card">
                    <h3>{identified}</h3>
                    <h2>{CLASS_NAMES[index]}</h2>
                    <p>{result_text}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                confidence_label,
                f"{confidence:.2f}%"
            )

            st.progress(float(prediction[index]))
            st.caption(confidence_note)
            st.warning(severity_warning)
            st.info(diagnosis_note)


# ---------------- DISEASE LIBRARY ----------------

elif page in ["Disease Library", "ರೋಗಗಳ ಮಾಹಿತಿ"]:

    if language == "English":
        title = "🌿 Arecanut Condition Library"
        intro = "Explore the nine categories supported by our AI classification model."

        descriptions = {
            "Bud Borer": "A pest-related condition affecting the arecanut bud.",
            "Healthy Foot": "A healthy arecanut plant foot region.",
            "Healthy Leaf": "A healthy arecanut leaf.",
            "Healthy Nut": "A healthy arecanut nut.",
            "Healthy Trunk": "A healthy arecanut trunk.",
            "Mahali / Koleroga": "A fungal disease affecting arecanut nuts.",
            "Stem Cracking": "Visible cracks or splits on the plant stem.",
            "Stem Bleeding": "Bleeding-like symptoms visible on the stem.",
            "Yellow Leaf Disease": "Yellowing symptoms affecting arecanut leaves."
        }

    else:
        title = "🌿 ಅಡಿಕೆ ರೋಗಗಳು ಮತ್ತು ಸ್ಥಿತಿಗಳ ಮಾಹಿತಿ"
        intro = "ನಮ್ಮ AI ಮಾದರಿಯು ಗುರುತಿಸಬಲ್ಲ ಒಂಬತ್ತು ವರ್ಗಗಳನ್ನು ಇಲ್ಲಿ ತಿಳಿಯಿರಿ."

        descriptions = {
            "Bud Borer": "ಅಡಿಕೆ ಗಿಡದ ಮೊಗ್ಗಿನ ಮೇಲೆ ಪರಿಣಾಮ ಬೀರುವ ಕೀಟದ ಸಮಸ್ಯೆ.",
            "Healthy Foot": "ಆರೋಗ್ಯಕರ ಅಡಿಕೆ ಗಿಡದ ಬುಡದ ಭಾಗ.",
            "Healthy Leaf": "ಆರೋಗ್ಯಕರ ಅಡಿಕೆ ಎಲೆ.",
            "Healthy Nut": "ಆರೋಗ್ಯಕರ ಅಡಿಕೆ ಕಾಯಿ.",
            "Healthy Trunk": "ಆರೋಗ್ಯಕರ ಅಡಿಕೆ ಕಾಂಡ.",
            "Mahali / Koleroga": "ಅಡಿಕೆ ಕಾಯಿಗೆ ಹಾನಿ ಉಂಟುಮಾಡುವ ಶಿಲೀಂಧ್ರ ರೋಗ.",
            "Stem Cracking": "ಅಡಿಕೆ ಕಾಂಡದ ಮೇಲೆ ಕಾಣಿಸುವ ಬಿರುಕುಗಳು.",
            "Stem Bleeding": "ಅಡಿಕೆ ಕಾಂಡದ ಮೇಲೆ ಕಾಣಿಸುವ ರಸಸ್ರಾವದ ಲಕ್ಷಣಗಳು.",
            "Yellow Leaf Disease": "ಅಡಿಕೆ ಎಲೆಗಳು ಹಳದಿ ಬಣ್ಣಕ್ಕೆ ತಿರುಗುವ ಲಕ್ಷಣಗಳು."
        }

    st.markdown(f"## {title}")
    st.write(intro)
    st.divider()

    for i in range(0, 9, 3):

        cols = st.columns(3)

        for j, col in enumerate(cols):

            index = i + j
            condition = CLASS_NAMES[index]

            with col:
                st.markdown(
                    f"""
                    <div class="section-card">
                        <h3>{index + 1:02d}</h3>
                        <h4 style="color:#ffffff;">
                            {condition}
                        </h4>
                        <p>{descriptions[condition]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )



# ---------------- ABOUT PAGE ----------------

elif page in ["About Project", "ಯೋಜನೆಯ ಬಗ್ಗೆ"]:

    if language == "English":
        title = "📘 About ArecaVision AI"
        objective = "Project Objective"
        objective_text = (
            "To develop an AI-driven system capable of "
            "classifying arecanut plant conditions from "
            "digital images using deep learning."
        )
        technology = "Technology Stack"
        workflow = "Project Workflow"
        steps = [
            "Collect arecanut image dataset.",
            "Organise images into nine categories.",
            "Preprocess and augment images.",
            "Train the MobileNetV2 classification model.",
            "Save the trained model.",
            "Upload images through the web application.",
            "Generate the predicted condition and confidence."
        ]
        future = "Future Scope"
        future_items = [
            "Expert-validated disease severity assessment.",
            "Larger and more diverse image datasets.",
            "Agricultural recommendations verified by experts.",
            "Mobile application development."
        ]

    else:
        title = "📘 ArecaVision AI ಯೋಜನೆಯ ಬಗ್ಗೆ"
        objective = "ಯೋಜನೆಯ ಉದ್ದೇಶ"
        objective_text = (
            "ಡೀಪ್ ಲರ್ನಿಂಗ್ ತಂತ್ರಜ್ಞಾನವನ್ನು ಬಳಸಿ ಡಿಜಿಟಲ್ "
            "ಚಿತ್ರಗಳ ಮೂಲಕ ಅಡಿಕೆ ಗಿಡದ ಸ್ಥಿತಿಯನ್ನು ವರ್ಗೀಕರಿಸುವ "
            "AI ಆಧಾರಿತ ವ್ಯವಸ್ಥೆಯನ್ನು ಅಭಿವೃದ್ಧಿಪಡಿಸುವುದು."
        )
        technology = "ಬಳಸಿದ ತಂತ್ರಜ್ಞಾನಗಳು"
        workflow = "ಯೋಜನೆಯ ಕಾರ್ಯವಿಧಾನ"
        steps = [
            "ಅಡಿಕೆ ಗಿಡದ ಚಿತ್ರಗಳ ಡೇಟಾಸೆಟ್ ಸಂಗ್ರಹಿಸುವುದು.",
            "ಚಿತ್ರಗಳನ್ನು ಒಂಬತ್ತು ವರ್ಗಗಳಾಗಿ ವಿಂಗಡಿಸುವುದು.",
            "ಚಿತ್ರಗಳನ್ನು ಸಂಸ್ಕರಿಸಿ ಡೇಟಾ ವೃದ್ಧಿ ಮಾಡುವುದು.",
            "MobileNetV2 ಮಾದರಿಯನ್ನು ತರಬೇತುಗೊಳಿಸುವುದು.",
            "ತರಬೇತಿ ಪಡೆದ ಮಾದರಿಯನ್ನು ಉಳಿಸುವುದು.",
            "ವೆಬ್ ಅಪ್ಲಿಕೇಶನ್ ಮೂಲಕ ಚಿತ್ರಗಳನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡುವುದು.",
            "ಮುನ್ಸೂಚಿತ ಸ್ಥಿತಿ ಮತ್ತು ವಿಶ್ವಾಸದ ಅಂಕವನ್ನು ತೋರಿಸುವುದು."
        ]
        future = "ಭವಿಷ್ಯದ ಅಭಿವೃದ್ಧಿ ಅವಕಾಶಗಳು"
        future_items = [
            "ತಜ್ಞರಿಂದ ಪರಿಶೀಲಿಸಲಾದ ರೋಗದ ತೀವ್ರತೆಯ ಮೌಲ್ಯಮಾಪನ.",
            "ಹೆಚ್ಚಿನ ಮತ್ತು ವೈವಿಧ್ಯಮಯ ಚಿತ್ರಗಳ ಡೇಟಾಸೆಟ್.",
            "ತಜ್ಞರಿಂದ ಪರಿಶೀಲಿಸಲಾದ ಕೃಷಿ ಸಲಹೆಗಳು.",
            "ಮೊಬೈಲ್ ಅಪ್ಲಿಕೇಶನ್ ಅಭಿವೃದ್ಧಿ."
        ]

    st.markdown(f"## {title}")

    st.markdown(
        f"""
        <div class="section-card">
            <h3>{objective}</h3>
            <p>{objective_text}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(f"### {technology}")

    st.write("""
    - Python – Programming language
    - TensorFlow – Deep learning framework
    - MobileNetV2 – Transfer learning architecture
    - NumPy – Numerical processing
    - Streamlit – Interactive web application
    - PIL – Image processing
    """)

    st.markdown(f"### {workflow}")

    for i, step in enumerate(steps, 1):
        st.write(f"**{i}.** {step}")

    st.markdown(f"### {future}")

    for item in future_items:
        st.write(f"🌱 {item}")

# ---------------- FOOTER ----------------

if language == "English":
    footer_text = """
    ARECAVISION AI | SMART AGRICULTURE RESEARCH<br>
    Academic Mini Project | Artificial Intelligence & Machine Learning
    """
else:
    footer_text = """
    ARECAVISION AI | ಸ್ಮಾರ್ಟ್ ಕೃಷಿ ಸಂಶೋಧನೆ<br>
    ಶೈಕ್ಷಣಿಕ ಮಿನಿ ಪ್ರಾಜೆಕ್ಟ್ | ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಮತ್ತು ಯಂತ್ರ ಕಲಿಕೆ
    """

st.markdown(
    f"""
    <div class="footer">
        {footer_text}
    </div>
    """,
    unsafe_allow_html=True
)
