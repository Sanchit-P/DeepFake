import os
import io
import cv2
import json
import torch
import hashlib
import base64
import numpy as np
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms

# Initialize FastAPI App
app = FastAPI(
    title="Explainable Deepfake & Authenticity Registry API",
    version="1.0.0"
)

# Enable CORS for Web UI integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Variables
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_dir = "./deepfake_verification_project"
model = None
face_cascade = None

data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.on_event("startup")
def load_artifacts():
    global model, face_cascade
    print(f"--> Binding Execution Device: {device}")

    # Load Haar Cascade checking root first
    xml_path = "haarcascade_frontalface_default.xml"
    if not os.path.exists(xml_path):
        xml_path = f"{base_dir}/haarcascade_frontalface_default.xml"
    
    face_cascade = cv2.CascadeClassifier(xml_path)
    print(f"--> Haar Cascade Loaded: {not face_cascade.empty()}")

    # Re-instantiate EfficientNet-B0 & Load Weights
    model = models.efficientnet_b0()
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    checkpoint_path = f"{base_dir}/checkpoints/best_model.pth"
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"--> SUCCESS: Loaded trained model weights from {checkpoint_path}!")
    else:
        print(f"--> WARNING: Checkpoint not found at {checkpoint_path}! Using default weights.")

    model = model.to(device)
    model.eval()

def generate_gradcam_base64(pil_face_img):
    model.eval()
    target_layer = model.features[-1]
    
    gradients, activations = [], []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)

    input_tensor = data_transforms(pil_face_img).unsqueeze(0).to(device)

    # Forward & Backward Pass
    output = model(input_tensor)
    target_score = output[0, 1]  # Index 1 = Fake

    model.zero_grad()
    target_score.backward()

    handle_fwd.remove()
    handle_bwd.remove()

    grads = gradients[0].cpu().data.numpy()[0]
    f_maps = activations[0].cpu().data.numpy()[0]

    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(f_maps.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * f_maps[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    if np.max(cam) != 0:
        cam = (cam - np.min(cam)) / np.max(cam)

    orig_np = np.array(pil_face_img.resize((224, 224)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap, 0.4, 0)

    # Convert overlay array to Base64 string
    overlay_pil = Image.fromarray(overlay)
    buffer = io.BytesIO()
    overlay_pil.save(buffer, format="JPEG")
    base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{base64_str}"

@app.post("/api/v1/verify-video")
async def verify_video_endpoint(file: UploadFile = File(...), sample_interval: int = 10, save_consent: str = Form("false")):
    if not file.filename.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Invalid file format.")

    temp_video_path = f"./temp_{file.filename}"
    
    try:
        contents = await file.read()
        with open(temp_video_path, "wb") as f:
            f.write(contents)

        video_sha256 = hashlib.sha256(contents).hexdigest()

        cap = cv2.VideoCapture(temp_video_path)
        frame_scores = []
        sample_face_crops = []
        frame_count = 0
        processed_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % sample_interval == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.15, minNeighbors=8, minSize=(100, 100)
                )

                for (x, y, w, h) in faces:
                    face_crop = frame[y:y+h, x:x+w]
                    if face_crop.size == 0:
                        continue

                    pil_img = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                    input_tensor = data_transforms(pil_img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probs = torch.softmax(outputs, dim=1)
                        fake_prob = probs[0][1].item()
                        frame_scores.append(fake_prob)

                        if len(sample_face_crops) < 1:
                            sample_face_crops.append(pil_img)

                        processed_count += 1

            frame_count += 1

        cap.release()

        if not frame_scores:
            return {
                "status": "Warning",
                "message": "No valid speaker faces detected.",
                "video_sha256": video_sha256
            }

        mean_score = float(np.mean(frame_scores))
        high_risk_ratio = sum(1 for p in frame_scores if p > 0.6) / len(frame_scores)
        verdict = "Manipulated" if mean_score>=0.7 else "Authentic"

        gradcam_b64 = generate_gradcam_base64(sample_face_crops[0]) if sample_face_crops else None

        registry_payload = {
            "video_sha256": video_sha256,
            "verification_result": verdict,
            "mean_fake_confidence": round(mean_score, 4),
            "analyzed_facial_frames": processed_count,
            "model_architecture": "EfficientNet-B0",
            "verification_status": "Verified"
        }

        registry_digest = hashlib.sha256(json.dumps(registry_payload, sort_keys=True).encode('utf-8')).hexdigest()

        return {
            "status": "Success",
            "verdict": verdict,
            "mean_fake_probability": round(mean_score * 100, 2),
            "evaluated_frames": processed_count,
            "video_file_hash": video_sha256,
            "registry_digest_hash": registry_digest,
            "explainability_heatmap": gradcam_b64,
            "payload": registry_payload
        }

    finally:
        if os.path.exists(temp_video_path):
            if save_consent == "true":
                #creates a archive folder if it doesnt exist already
                archive_dir = os.path.join(base_dir, "collected_dataset")
                os.makedirs(archive_dir, exist_ok=True)
                # Move/copy the temp file into the permanent dataset directory
                permanent_path = os.path.join(archive_dir, file.filename)
                os.rename(temp_video_path, permanent_path)
                print(f"--> User opted-in. Video saved to: {permanent_path}")
            else:
                # Default behavior: delete the temp file
                os.remove(temp_video_path)