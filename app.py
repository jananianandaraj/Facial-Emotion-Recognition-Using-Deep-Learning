
import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image

st.set_page_config(
    page_title="Facial Emotion Recognition",
    page_icon="😊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
.title {
    text-align: center;
    color: #60A5FA;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 17px;
}
.result {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">😊 Facial Emotion Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect Five Human Emotions Using Deep Learning</div>',
    unsafe_allow_html=True
)

st.divider()

# Five emotions
selected_emotions = [
    "happy",
    "sad",
    "angry",
    "fear",
    "surprise"
]

emotion_icons = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fear": "😨",
    "surprise": "😲"
}

st.sidebar.title("Navigation")

option = st.sidebar.radio(
    "Choose Input Method",
    ["Upload Image", "Live Camera"]
)


def detect_emotion(image):
    result = DeepFace.analyze(
        img_path=image,
        actions=["emotion"],
        detector_backend="opencv",
        enforce_detection=False,
        align=True
    )

    return result[0]


def show_result(result):

    all_emotions = result["emotion"]

    # Display only five emotions
    filtered_emotions = {
        emotion: float(all_emotions[emotion])
        for emotion in selected_emotions
    }

    dominant_emotion = max(
        filtered_emotions,
        key=filtered_emotions.get
    )

    confidence = filtered_emotions[dominant_emotion]

    st.success("Emotion Detected!")

    st.markdown(
        f"""
        <div class="result">
            <h2>{emotion_icons[dominant_emotion]} 
            {dominant_emotion.upper()}</h2>
            <h3>{confidence:.2f}%</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Five Emotion Analysis")

    st.bar_chart(filtered_emotions)

    st.subheader("Emotion Confidence Scores")

    for emotion, score in filtered_emotions.items():
        st.write(
            f"{emotion_icons[emotion]} {emotion.capitalize()}: "
            f"{score:.2f}%"
        )


# Upload Image
if option == "Upload Image":

    st.subheader("Upload Your Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        with col2:

            if st.button("Detect Emotion"):

                with st.spinner("Analyzing emotion..."):

                    try:
                        image_bgr = cv2.cvtColor(
                            image_array,
                            cv2.COLOR_RGB2BGR
                        )

                        result = detect_emotion(image_bgr)

                        show_result(result)

                    except Exception as e:
                        st.error(f"Error: {e}")


# Live Camera
elif option == "Live Camera":

    st.subheader("Live Facial Emotion Detection")

    camera_image = st.camera_input("Take a picture")

    if camera_image is not None:

        if st.button("Analyze Camera Image"):

            try:
                image = Image.open(
                    camera_image
                ).convert("RGB")

                image_array = np.array(image)

                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                with st.spinner("Analyzing emotion..."):

                    result = detect_emotion(image_bgr)

                show_result(result)

            except Exception as e:
                st.error(f"Error: {e}")


st.divider()

st.markdown(
    "<center>Facial Emotion Recognition | MCA Project</center>",
    unsafe_allow_html=True
)
