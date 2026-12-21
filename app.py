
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

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "AI Disease Detection",
        "Disease Library",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### PROJECT STATUS")
st.sidebar.success("Disease classification model ready")
st.sidebar.caption("Deep Learning | MobileNetV2")

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>🌴 ArecaVision AI</h1>
        <p>Intelligent Arecanut Disease Detection
        and Plant Health Analysis</p>
        <p>Transforming agricultural images into
        meaningful AI-powered insights.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Welcome to Smart Arecanut Analysis")

    st.write(
        "An AI-powered academic project that uses "
        "deep learning to identify arecanut plant "
        "conditions from uploaded images."
    )

    a, b, c = st.columns(3)

    with a:
        st.metric("Detection Categories", "09")

    with b:
        st.metric("Deep Learning Model", "MobileNetV2")

    with c:
        st.metric("Image Resolution", "224 × 224")

    st.divider()

    st.markdown("## Explore the Platform")

    x, y = st.columns(2)

    with x:
        st.markdown("""
        <div class="section-card">
            <h3>🔬 AI Disease Detection</h3>
            <p>Upload an arecanut image and obtain
            an AI-generated condition prediction
            with its confidence score.</p>
        </div>
        """, unsafe_allow_html=True)

    with y:
        st.markdown("""
        <div class="section-card">
            <h3>🌱 Disease Library</h3>
            <p>Explore the nine disease and healthy
            condition categories supported by
            the classification model.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Select AI Disease Detection from the sidebar "
        "to begin analysing an image."
    )

# ---------------- DETECTION PAGE ----------------

elif page == "AI Disease Detection":

    st.markdown("## 🔬 AI Disease Detection")
    st.write(
        "Upload a clear image of an arecanut plant, "
        "leaf, nut or trunk for classification."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Choose your arecanut image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1])

        with left:
            st.image(
                image,
                caption="Uploaded Plant Image",
                use_container_width=True
            )

        with right:
            st.markdown("### Image Information")
            st.write("Image successfully uploaded.")
            st.write("Format:", uploaded_file.type)
            st.write("Original size:", image.size)

            detect = st.button(
                "🔍 Analyse Image",
                use_container_width=True
            )

        if detect:

            if not MODEL_PATH.exists():
                st.error(
                    "Model file not found. Check that "
                    "the .keras file is beside app.py."
                )
                st.stop()

            with st.spinner("AI is analysing your image..."):

                model = load_model()

                resized = image.resize((224, 224))

                arr = np.array(resized).astype("float32")
                arr = arr / 255.0
                arr = np.expand_dims(arr, axis=0)

                prediction = model.predict(arr, verbose=0)[0]

                index = int(np.argmax(prediction))
                confidence = float(prediction[index] * 100)

            st.divider()
            st.markdown("## ✨ Analysis Result")

            st.markdown(
                f"""
                <div class="section-card">
                    <h3>IDENTIFIED CONDITION</h3>
                    <h2>{CLASS_NAMES[index]}</h2>
                    <p>AI classification result</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(float(prediction[index]))

            st.caption(
                "Confidence is the model's prediction score, "
                "not a guarantee of diagnostic accuracy."
            )

            st.warning(
                "Severity assessment is not currently "
                "validated or predicted by this model. "
                "Expert-verified severity annotations "
                "are needed for that functionality."
            )

            st.info(
                "This result is an AI prediction, not a "
                "confirmed agricultural diagnosis."
            )

# ---------------- DISEASE LIBRARY ----------------

elif page == "Disease Library":

    st.markdown("## 🌿 Arecanut Condition Library")

    st.write(
        "The classification model supports the "
        "following nine categories."
    )

    descriptions = {
        "Bud Borer": "A pest-related condition affecting the bud.",
        "Healthy Foot": "Healthy arecanut plant foot region.",
        "Healthy Leaf": "Healthy arecanut leaf.",
        "Healthy Nut": "Healthy arecanut nut.",
        "Healthy Trunk": "Healthy arecanut trunk.",
        "Mahali / Koleroga": "A fungal disease affecting arecanut.",
        "Stem Cracking": "Visible cracking on the plant stem.",
        "Stem Bleeding": "Bleeding symptoms visible on the stem.",
        "Yellow Leaf Disease": "Yellowing symptoms on arecanut leaves."
    }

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

elif page == "About Project":

    st.markdown("## About ArecaVision AI")

    st.markdown("""
    <div class="section-card">
        <h3>Project Objective</h3>
        <p>To develop an AI-driven system capable of
        classifying arecanut plant conditions from
        digital images using deep learning.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    st.write("""
    - Python – Programming language
    - TensorFlow – Deep learning framework
    - MobileNetV2 – Transfer learning architecture
    - NumPy – Numerical processing
    - Streamlit – Interactive web application
    - PIL – Image processing
    """)

    st.markdown("### Project Workflow")

    st.write("""
    1. Collect arecanut image dataset.
    2. Organise images into nine categories.
    3. Preprocess and augment images.
    4. Train the MobileNetV2 classification model.
    5. Save the trained model.
    6. Upload images through the web application.
    7. Generate the predicted condition and confidence.
    """)

    st.markdown("### Future Scope")

    st.write("""
    - Expert-validated disease severity assessment.
    - Larger and more diverse image datasets.
    - Agricultural recommendations verified by experts.
    - Mobile application development.
    """)

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    ARECAVISION AI | SMART AGRICULTURE RESEARCH<br>
    Academic Mini Project | Artificial Intelligence & Machine Learning
</div>
""", unsafe_allow_html=True)
