import tempfile
import os

import pandas as pd
import streamlit as st

from emotion_core import analyze_emotion


DETECTOR_BACKENDS = ["opencv", "retinaface", "mediapipe", "mtcnn"]


def main():
    st.set_page_config(page_title="Emotion AI – Web Demo", layout="centered")

    st.title("Emotion AI – Facial Emotion Recognition (Web Demo)")
    st.write(
        "Upload a face image, select a face detector backend, and let the model "
        "estimate the dominant emotion and emotion distribution."
    )

    backend = st.selectbox(
        "Face detector backend",
        options=DETECTOR_BACKENDS,
        index=0,
        help="Different backends may have different speed/accuracy trade-offs.",
    )

    uploaded_file = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded image", use_column_width=True)

        if st.button("Analyze emotion"):
            with st.spinner("Analyzing..."):
                temp_path = None
                try:
                    # Write uploaded image to a temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        temp_path = tmp.name

                    # Run emotion analysis
                    dominant, confidence, emotions = analyze_emotion(
                        image_path=temp_path,
                        detector_backend=backend,
                    )

                    st.subheader("Results")
                    st.write(f"**Dominant emotion:** `{dominant}`")
                    st.write(f"**Face detection confidence:** {confidence:.2f}")

                    if emotions:
                        df = pd.DataFrame(
                            {
                                "emotion": list(emotions.keys()),
                                "score": [float(v) for v in emotions.values()],
                            }
                        ).sort_values("score", ascending=False)

                        st.write("### Emotion distribution")
                        st.dataframe(df.set_index("emotion"))
                        st.bar_chart(df.set_index("emotion"))
                    else:
                        st.warning("No emotion scores returned by the model.")

                except Exception as e:
                    st.error(f"An error occurred during analysis:\n\n`{e}`")

                finally:
                    # Always delete the temporary file
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)


if __name__ == "__main__":
    main()
