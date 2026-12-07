
import streamlit as st

st.set_page_config(
    page_title="AI-Assisted Robotic Surgery",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 AI-Assisted Robotic Surgery")
st.subheader("YOLO26n Semantic Segmentation")
st.caption("An educational AI prototype for laparoscopic gallbladder surgery")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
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
        "This project uses Artificial Intelligence and "
        "semantic segmentation to identify anatomical "
        "structures in laparoscopic gallbladder surgery images."
    )

    st.info(
        "Explore the dashboard using the navigation menu."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Images", "8,080")
    col2.metric("Semantic Classes", "13")
    col3.metric("Model", "YOLO26n-sem")

    st.subheader("Project Features")

    st.write("• Gallbladder surgery educational information")
    st.write("• Laparoscopic video upload interface")
    st.write("• AI semantic segmentation demonstration")
    st.write("• Model performance evaluation")

elif page == "Gallbladder Surgery":
    st.header("Gallbladder Surgery")

    st.write(
        "Cholecystectomy is a surgical procedure "
        "in which the gallbladder is removed."
    )

    st.subheader("Important Anatomical Structures")

    st.write("• Liver")
    st.write("• Gallbladder")
    st.write("• Cystic duct")
    st.write("• Gastrointestinal tract")

    st.subheader("Common Surgical Instruments")

    st.write("• Grasper")
    st.write("• L-hook electrocautery")

    st.info(
        "This section provides general educational "
        "information and is not a surgical guide."
    )

elif page == "AI Video Segmentation":
    st.header("AI Video Segmentation")

    st.write(
        "Upload a laparoscopic surgery video "
        "to preview it in the dashboard."
    )

    uploaded_video = st.file_uploader(
        "Upload surgery video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:
        st.success("Video uploaded successfully!")
        st.video(uploaded_video)

    st.warning(
        "AI prediction integration will be added "
        "after connecting the trained model."
    )

elif page == "Model Performance":
    st.header("Model Performance")

    st.subheader("Fine-tuned Model - Validation Results")

    col1, col2 = st.columns(2)

    col1.metric("Pixel Accuracy", "88.5%")
    col2.metric("Mean IoU", "68.2%")

    st.caption(
        "Results obtained on the validation dataset "
        "after five additional training epochs. "
        "These are not final test results."
    )

    st.subheader("Dataset Information")

    st.write("Dataset: CholecSeg8k")
    st.write("Total images: 8,080")
    st.write("Number of semantic classes: 13")

    st.info(
        "This is an educational prototype and has "
        "not been clinically validated."
    )
