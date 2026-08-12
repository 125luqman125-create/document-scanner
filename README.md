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


📷 Using the Application
Step 1

Upload a document photograph.

Step 2

The application detects the document boundary.

Step 3

The detected corners are displayed in the detection preview.

Step 4

Perspective distortion is corrected.

Step 5

The document is cropped and straightened.

Step 6

An enhanced B&W version is generated.

Step 7

Download either:

Color Scan
B&W Scan

📥 Output

The application produces two main results:

Color Scan

A perspective-corrected and cropped version of the original document.

B&W Scan

An enhanced black-and-white version designed to resemble a traditional document scanner.

🎯 Project Goals

This project was developed to gain practical experience with:

Image preprocessing
Edge detection
Morphological operations
Contour analysis
Polygon approximation
Perspective transformation
Image enhancement
OpenCV
Streamlit application development
Git and GitHub project management

🔮 Future Improvements
Possible future improvements include:

✋ Manual corner selection

📷 Real-time camera scanning

📄 Multiple document detection

🔄 Automatic image rotation

🎨 Better shadow removal

📝 OCR text extraction

📑 PDF generation

📱 Mobile-friendly interface

🤖 Deep-learning based document detection

📌 Project Status
Current Status: Functional

The application can automatically detect, crop, straighten, enhance, and download document scans through a Streamlit interface.

👨‍💻 Project
Document Scanner & Auto Crop

Computer Vision Mentorship Project

Built with Python and OpenCV.


### Step 13.4 — Save

Press:

```text
Ctrl + S