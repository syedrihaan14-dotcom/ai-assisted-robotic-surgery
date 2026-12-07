
import streamlit as st
import numpy as np
import cv2
import os
import tempfile
from ultralytics import YOLO

st.set_page_config(
    page_title="AI-Assisted Robotic Surgery",
    page_icon="🏥",
    layout="wide"
)


st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
        color: #123B5D;
    }

    h1, h2, h3 {
        color: #123B5D !important;
    }

    p, label, span {
        color: #123B5D;
    }

    [data-testid="stSidebar"] {
        background-color: #E5EEF5;
    }

    [data-testid="stSidebar"] * {
        color: #123B5D !important;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #D9E3EC;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return YOLO("best.pt")

st.title("🏥 AI-Assisted Robotic Surgery")
st.subheader("YOLO26n Semantic Segmentation")
st.caption("Educational AI prototype for laparoscopic gallbladder surgery")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Gallbladder Surgery",
        "AI Video Segmentation",
        "Model Performance"
    ]
)

if page == "Home":
    st.header("Project Overview")
    st.write(
        "This project uses artificial intelligence and "
        "semantic segmentation to identify anatomical "
        "structures in laparoscopic gallbladder surgery."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Images", "8,080")
    col2.metric("Semantic Classes", "13")
    col3.metric("Model", "YOLO26n-sem")

    st.info("Select a feature from the sidebar to explore the application.")

elif page == "Gallbladder Surgery":
    st.header("Gallbladder Surgery")
    st.write(
        "Cholecystectomy is a surgical procedure in which "
        "the gallbladder is removed."
    )

    st.subheader("Important Anatomical Structures")
    st.write("• Liver")
    st.write("• Gallbladder")
    st.write("• Cystic duct")
    st.write("• Gastrointestinal tract")

    st.subheader("Common Surgical Instruments")
    st.write("• Grasper")
    st.write("• L-hook electrocautery")

    st.info("This section is for general educational purposes only.")

elif page == "AI Video Segmentation":
    st.header("AI Video Segmentation")
    st.write("Upload a laparoscopic surgery video to generate an AI segmentation preview.")

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("Generate AI Segmentation"):
            input_path = None
            output_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".mp4"
                ) as input_file:
                    input_file.write(uploaded_video.getvalue())
                    input_path = input_file.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error("Could not open this video.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not fps or fps <= 0:
                        fps = 15

                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".mp4"
                    ) as output_file:
                        output_path = output_file.name

                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        output_path, fourcc, fps, (width, height)
                    )

                    if not writer.isOpened():
                        st.error("Could not create the output video.")
                    else:
                        st.info("Loading the trained YOLO model...")
                        model = load_model()

                        # Fixed colours for the 13 semantic classes
                        palette = np.array([
                            [0, 0, 0],
                            [255, 80, 80],
                            [80, 255, 80],
                            [80, 80, 255],
                            [255, 200, 50],
                            [255, 50, 200],
                            [50, 220, 220],
                            [50, 50, 180],
                            [180, 100, 255],
                            [255, 140, 50],
                            [50, 180, 255],
                            [180, 255, 80],
                            [200, 200, 200]
                        ], dtype=np.uint8)

                        progress = st.progress(0)
                        status = st.empty()
                        frame_count = 0
                        max_frames = 300

                        while frame_count < max_frames:
                            ret, frame = cap.read()

                            if not ret:
                                break

                            prediction = model.predict(
                                source=frame,
                                imgsz=256,
                                device="cpu",
                                verbose=False
                            )

                            semantic_mask = prediction[0].semantic_mask

                            if semantic_mask is None:
                                raise RuntimeError(
                                    "The model did not return a semantic mask."
                                )

                            mask = semantic_mask.data.cpu().numpy().squeeze()

                            mask = cv2.resize(
                                mask.astype(np.uint8),
                                (width, height),
                                interpolation=cv2.INTER_NEAREST
                            )

                            valid = (mask > 0) & (mask < len(palette))
                            colour_mask = np.zeros_like(frame)
                            colour_mask[valid] = palette[mask[valid]]

                            blended = cv2.addWeighted(
                                frame, 0.65, colour_mask, 0.35, 0
                            )
                            blended[~valid] = frame[~valid]

                            writer.write(blended)

                            frame_count += 1
                            progress.progress(
                                min(frame_count / max_frames, 1.0)
                            )
                            status.write(
                                f"Processed {frame_count} frames..."
                            )

                        cap.release()
                        writer.release()

                        if frame_count > 0:
                            st.success(
                                f"AI segmentation completed for {frame_count} frames!"
                            )
                            st.subheader("AI Segmented Video")
                            st.video(output_path)

                            with open(output_path, "rb") as video_file:
                                st.download_button(
                                    "Download AI Segmented Video",
                                    data=video_file.read(),
                                    file_name="AI_Segmented_Video.mp4",
                                    mime="video/mp4"
                                )

                            if frame_count == max_frames:
                                st.warning(
                                    "The demo limit of 300 frames was reached. "
                                    "Only the processed portion is included."
                                )
                        else:
                            st.error("No readable frames were found.")

            except Exception as e:
                st.error(f"Segmentation error: {e}")

            finally:
                if 'cap' in locals():
                    cap.release()
                if 'writer' in locals():
                    writer.release()
                for path in [input_path, output_path]:
                    if path and os.path.exists(path):
                        os.remove(path)

    st.divider()
    st.subheader("13-Class Semantic Segmentation Colour Legend")

    class_names = [
        "Black Background",
        "Abdominal Wall",
        "Liver",
        "Gastrointestinal Tract",
        "Fat",
        "Grasper",
        "Connective Tissue",
        "Blood",
        "Cystic Duct",
        "L-hook Electrocautery",
        "Gallbladder",
        "Hepatic Vein",
        "Liver Ligament"
    ]

    class_colours = [
        "#000000",
        "#5050FF",
        "#50FF50",
        "#FF5050",
        "#32C8FF",
        "#C832FF",
        "#DCDC32",
        "#B43232",
        "#FF64B4",
        "#328CFF",
        "#FFB432",
        "#50FFB4",
        "#C8C8C8"
    ]

    legend_columns = st.columns(3)

    for i, name in enumerate(class_names):
        with legend_columns[i % 3]:
            st.markdown(
                f'<span style="display:inline-block;'
                f'width:16px;height:16px;'
                f'background-color:{class_colours[i]};'
                f'margin-right:9px;border:1px solid gray;"></span>'
                f'{i}. {name}',
                unsafe_allow_html=True
            )

elif page == "Model Performance":
    st.header("Model Performance")
    st.subheader("Fine-tuned Model - Validation Results")

    col1, col2 = st.columns(2)
    col1.metric("Pixel Accuracy", "88.5%")
    col2.metric("Mean IoU", "68.2%")

    st.caption(
        "Validation results after five additional training epochs. "
        "These are not final test results."
    )

    st.subheader("Dataset Information")
    st.write("Dataset: CholecSeg8k")
    st.write("Total images: 8,080")
    st.write("Semantic classes: 13")

    st.info(
        "This is an educational prototype, not a clinically "
        "validated surgical guidance system."
    )
