# Setup & Execution Guide: Explainable Deepfake Detection & Authenticity Registry

This guide explains how to set up and run the **Explainable Deepfake Detection and Authenticity Registry** web application locally on a new machine. 

Because the system uses a decoupled architecture—a **FastAPI backend** for machine learning inference and cryptographic hashing, and a **Streamlit frontend** for the user dashboard—you will need to run both services simultaneously in two separate terminal windows.

---

## 1. Prerequisites & Required Files

Before starting, ensure you have the following installed on your machine:
* **Python 3.10** (via **Miniconda** or **Anaconda** is strongly recommended)
* **Git** (if cloning the repository)

### Required Project Folder Structure
Ensure your local project directory matches this exact hierarchy so the backend can locate the model weights and face detector:

```text
YOUR_WORKSPACE_FOLDER/
├── deepfake_verification_project/
│   └── checkpoints/
│       └── best_model.pth                 # Trained EfficientNet-B0 weights
├── haarcascade_frontalface_default.xml    # OpenCV face detector XML
├── server.py                              # FastAPI backend server
└── app.py                                 # Streamlit frontend dashboard
```
*(Note: Because `best_model.pth` is a large binary file, make sure you copy it directly from our shared Google Drive or storage folder into `deepfake_verification_project/checkpoints/`.)*

---

## 2. Environment Setup & Installation

1. **Open your terminal:**
   * **Windows:** Open **Miniconda Prompt** or **Anaconda Prompt** from your Start Menu. *(Avoid using standard Windows PowerShell unless `conda` is added to your system PATH).*
   * **Mac/Linux:** Open your standard **Terminal**.

2. **Navigate to your project folder:**
   ```bash
   cd path/to/YOUR_WORKSPACE_FOLDER
   ```

3. **Create and activate a dedicated Conda environment:**
   ```bash
   conda create -n deepfake_env python=3.10 -y
   conda activate deepfake_env
   ```
   *(Your terminal prompt should now show `(deepfake_env)` on the left.)*

4. **Install PyTorch:**
   * **If you have an NVIDIA GPU (CUDA):** Install the CUDA-enabled version from [pytorch.org](https://pytorch.org/get-started/locally/).
   * **If you are running on CPU (or Mac):**
     ```bash
     pip install torch torchvision
     ```

5. **Install Web & Computer Vision Dependencies:**
   ```bash
   pip install fastapi uvicorn python-multipart streamlit requests opencv-python pillow numpy
   ```

---

## 3. Running the Web Application

You must keep **two separate terminal windows** open while using the app.

### Terminal 1: Start the FastAPI Backend
1. In your first terminal, verify `(deepfake_env)` is active and you are inside `YOUR_WORKSPACE_FOLDER`.
2. Start the Uvicorn server:
   ```bash
   uvicorn server:app --reload --port 8000
   ```
3. **Verify it is working:** Wait until you see `Application startup complete.` and `--> SUCCESS: Loaded trained model weights` in the console. *(Leave this terminal running in the background).*

### Terminal 2: Start the Streamlit Webpage
1. Open a **second, separate** Miniconda/Anaconda Prompt (or Terminal) window.
2. Navigate to `YOUR_WORKSPACE_FOLDER` and activate the environment:
   ```bash
   conda activate deepfake_env
   ```
3. Launch the Streamlit UI:
   ```bash
   streamlit run app.py
   ```
4. **Access the Webpage:** A browser tab will automatically open at **`http://localhost:8501`**.

---

## 4. How to Test the System
1. On the webpage (`http://localhost:8501`), drag and drop any `.mp4`, `.avi`, or `.mov` video containing a clear frontal view of a speaker's face.
2. Click **Run Deepfake Analysis**.
3. The dashboard will display:
   * **Overall Verdict** (`Authentic` or `Manipulated`) & **Mean Deepfake Score**
   * **Grad-CAM Facial Explainability Heatmap** highlighting the regions analyzed by the model
   * **SHA-256 Cryptographic Hashes** (both the raw video binary hash and the JSON registry payload digest)

---

## 5. Common Troubleshooting

* **`'conda' is not recognized` (Windows):** You opened standard PowerShell or Command Prompt instead of **Miniconda/Anaconda Prompt**. Search for "Miniconda Prompt" in the Windows Start Menu and run your commands there.
* **`Could not connect to the backend!` error on the webpage:** Terminal 1 (`uvicorn server:app`) is either closed or crashed. Check Terminal 1 for error messages and ensure it is running on port `8000`.
* **`WARNING: Checkpoint not found` in Terminal 1:** Double-check that `best_model.pth` is placed inside `deepfake_verification_project/checkpoints/` and not in the root folder.
* **`No valid speaker faces detected`:** The OpenCV Haar Cascade requires a clear, well-lit, front-facing subject (`minSize=(100, 100)`). Try testing with a closer or better-lit video clip.