import streamlit as st
import requests
import base64
from PIL import Image
import io

# Page Configuration
st.set_page_config(page_title="Deepfake Verification Registry", page_icon="🎥", layout="wide")

st.title("Video Authenticity & Registry System")
st.write("Upload an MP4 conference recording to evaluate deepfake probability, view Grad-CAM heatmaps, and generate a SHA-256 registry payload.")

# File Uploader
uploaded_file = st.file_uploader("Choose a video file (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Display the uploaded video
    st.video(uploaded_file)
    save_consent = st.checkbox("Consent to store and use this video for future model improvement and dataset expansion", value=False)
    
    if st.button("Run Deepfake Analysis", type="primary"):
        with st.spinner("Processing facial frames & evaluating deepfake probability... This might take a minute."):
            
            # Prepare file for FastAPI
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            data = {"save_consent": str(save_consent).lower()}
            try:
                # Send request to your FastAPI backend
                response = requests.post("http://127.0.0.1:8000/api/v1/verify-video", files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if data.get("status") == "Warning":
                        st.warning(data.get("message"))
                    else:
                        st.success("Analysis Complete!")
                        
                        # --- Display Results Metrics ---
                        st.subheader("Verification Metrics")
                        col1, col2, col3 = st.columns(3)
                        verdict = data.get("verdict")
                        
                        col1.metric("Overall Verdict", verdict, 
                                    delta="ALERT" if verdict == "Manipulated" else "Authentic", 
                                    delta_color="inverse" if verdict == "Manipulated" else "normal")
                        col2.metric("Mean Deepfake Score", f"{data.get('mean_fake_probability')}%")
                        col3.metric("Evaluated Frames", data.get("evaluated_frames"))
                        
                        st.divider()
                        
                        # --- Grad-CAM Heatmap Display ---
                        st.subheader("Facial Explainability (Grad-CAM Overlay)")
                        gradcam_b64 = data.get("explainability_heatmap")
                        if gradcam_b64:
                            # Decode base64 image string from the API
                            img_data = gradcam_b64.split(",")[1]
                            img_bytes = base64.b64decode(img_data)
                            img = Image.open(io.BytesIO(img_bytes))
                            
                            st.image(img, caption="Grad-CAM Spatial Heatmap highlighting manipulated regions", width=500)
                        else:
                            st.info("No heatmap generated (no faces detected or error).")
                        
                        st.divider()
                        
                        # --- SHA-256 Authenticity Registry ---
                        st.subheader("Cryptographic Authenticity Payload")
                        st.code(f"Video Binary SHA-256 Digest : {data.get('video_file_hash')}")
                        st.code(f"Registry Payload Hash       : {data.get('registry_digest_hash')}")
                        
                        with st.expander("View Full Registry JSON Payload"):
                            st.json(data.get("payload"))
                else:
                    st.error(f"Error from backend: {response.status_code} - {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to the backend! Make sure 'uvicorn server:app --reload' is running in another terminal.")