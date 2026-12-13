# Traffic Light Detection Using YOLOv8

## Project Overview

**TrafficVision AI** is an intelligent traffic light detection system developed using YOLOv8. It detects traffic lights in images and videos and identifies their visible states as:

- Red
- Yellow
- Green

The project includes an interactive Streamlit web application that allows users to upload images and videos, run traffic light detection, visualize bounding boxes and confidence scores, and download processed results.

## Project Objectives

- Detect traffic lights in traffic scenes.
- Identify traffic light states: Red, Yellow, and Green.
- Apply deep learning using a pretrained YOLOv8 model.
- Evaluate object detection performance.
- Develop an interactive image and video detection application.

## Dataset

The model was trained using the Traffic Lights dataset from Roboflow Universe.

- **Dataset:** [Traffic Lights Dataset](https://universe.roboflow.com/yololearning-5bim4/traffic-lights-yulcv/dataset/1)
- **Format:** YOLOv8
- **Image Size:** 640 × 640
- **Classes:** Green, Red, Yellow
- **Total Images:** 6,874
- **Training Images:** 4,803
- **Validation Images:** 1,382
- **Test Images:** 689
- **License:** CC BY 4.0

Dataset attribution: Traffic Lights dataset from Roboflow Universe, licensed under CC BY 4.0.

## Model

- **Architecture:** YOLOv8n
- **Framework:** Ultralytics
- **Training Platform:** Google Colab
- **GPU:** NVIDIA T4
- **Configured Epochs:** 100
- **Actual Training:** 30 epochs (Early Stopping)
- **Image Size:** 640
- **Batch Size:** 16

## Model Evaluation

The model was evaluated on the held-out test dataset.

| Metric | Score |
|---|---:|
| Precision | 98.27% |
| Recall | 96.33% |
| mAP@50 | 98.23% |
| mAP@50-95 | 73.50% |

## Application Features

- Upload traffic scene images.
- Detect traffic lights using YOLOv8.
- Identify Red, Yellow, and Green traffic lights.
- Display bounding boxes and detection confidence.
- Upload and process traffic videos.
- View and download processed video results.
- Adjust the detection confidence threshold.

## Project Structure

```text
Traffic-Light-Detection/
│
├── model/
│   ├── best.pt
│   └── predict.py
│
├── notebooks/
│   └── traffic_light_detection.ipynb
│
├── app.py
├── requirements.txt
├── README.md
├── CONTRIBUTIONS.md
├── PROJECT_DOCUMENTATION.docx
├── PROJECT_PRESENTATION.pptx
└── .gitignore
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

2. Navigate to the cloned repository folder:

```bash
cd YOUR_REPOSITORY
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Install FFmpeg:

```powershell
winget install Gyan.FFmpeg
```

Restart the terminal after installation if necessary.

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your web browser.

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- PyTorch
- OpenCV
- Streamlit
- FFmpeg
- Google Colab
- Roboflow

## Project Team

- **Mohamed Hosny**
- **Yassin Mohamed**

For detailed task allocation, see [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## Project Documentation

- [Project Documentation](PROJECT_DOCUMENTATION.docx)
- [Project Presentation](PROJECT_PRESENTATION.pptx)

## Acknowledgment

The dataset is provided by Roboflow Universe and is licensed under CC BY 4.0. Appropriate attribution is provided to the original dataset source.