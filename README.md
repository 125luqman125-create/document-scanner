# 📄 Document Scanner & Auto Crop

A Computer Vision based document scanner that automatically detects a document from a photograph, identifies its four corners, corrects perspective distortion, crops the document, and generates a clean black-and-white scanned version.

The application is built using **Python, OpenCV, NumPy, and Streamlit**.

---

## 🚀 Features

- 📤 Upload document images
- 🔍 Automatic document detection
- 📐 Four-corner detection
- 📏 Perspective correction
- ✂️ Automatic document cropping
- 📝 Black-and-white document enhancement
- 🖼️ Detection preview
- 📥 Download processed documents
- 🌐 Interactive Streamlit web interface
- 📱 Works with tilted and perspective-distorted document photographs

---

## 🧠 Computer Vision Pipeline

The project follows this processing pipeline:

```text
Input Image
     ↓
Image Preprocessing
     ↓
Grayscale Conversion
     ↓
Document Detection
     ↓
Contour / Boundary Analysis
     ↓
Four Corner Detection
     ↓
Corner Ordering
     ↓
Perspective Transformation
     ↓
Document Cropping
     ↓
Image Enhancement
     ↓
Black & White Scan
     ↓
Final Output



## Project Structure

document_scanner/
│
├── app.py
│
├── README.md
│
├── requirements.txt
│
├── dataset/
│   │
│   ├── input_images/
│   │   └── document1.jpeg
│   │
│   └── output_images/
│       ├── gray.jpg
│       ├── edges.jpg
│       ├── closed.jpg
│       ├── document_detection.jpg
│       ├── warped.jpg
│       └── enhanced.jpg
│
└── src/
    │
    ├── scanner.py
    ├── perspective_utils.py
    └── test_environment.py



    🛠️ Technologies Used

    | Technology | Purpose                              |
| ---------- | ------------------------------------ |
| Python     | Main programming language            |
| OpenCV     | Computer Vision and image processing |
| NumPy      | Numerical operations                 |
| Pillow     | Image conversion and downloading     |
| Streamlit  | Web application interface            |
| Conda      | Environment management               |


🔍 Document Detection

The scanner uses image processing techniques to locate the document.

The general process is:

Image
 ↓
Grayscale
 ↓
Blur
 ↓
Threshold / Edge Processing
 ↓
Morphological Processing
 ↓
Contour Detection
 ↓
Contour Filtering
 ↓
Quadrilateral Detection


🌐 Streamlit Application

The project includes an interactive Streamlit application.

Run:

streamlit run app.py

The application provides:

Upload Image
      ↓
Original Image
      ↓
Document Detection
      ↓
Straightened Document
      ↓
Enhanced Scan
      ↓
Download



How to Run

Activate the Conda environment:

conda activate document_scanner

Run the Streamlit application:

streamlit run app.py

Project Objective

The objective of this project is to build a practical Computer Vision based document scanner that can transform a photographed document into a straightened and enhanced digital scan.

Author

Muhammad Luqman

BS Computer Science

Computer Vision Mentorship Project


### 5. Save

Press:

**`Ctrl + S`**

That's it for **Step 1**.

**Do not modify `app.py`, `scanner.py`, or anything inside `src` yet.**

When you have saved `README.md`, tell me **"Step 1 done"** and I will give you **Step 2 only**.