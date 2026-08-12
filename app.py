import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import sys
import os


# ============================================================
# IMPORT SCANNER
# ============================================================

sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "src"
    )
)

from scanner import scan_document


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Document Scanner",
    page_icon="📄",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("📄 Document Scanner")

st.write(
    "Upload a photograph of a document and automatically "
    "detect, crop, straighten, and enhance it."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Scanner")

    st.write(
        "This application uses Computer Vision techniques "
        "to detect the document boundary and correct "
        "perspective distortion."
    )

    st.divider()

    st.subheader("Processing Pipeline")

    st.write("1. 📷 Upload image")
    st.write("2. 🔍 Detect document")
    st.write("3. 📐 Detect corners")
    st.write("4. 🔄 Correct perspective")
    st.write("5. ✂️ Crop document")
    st.write("6. 📝 Enhance scan")


# ============================================================
# FILE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "📤 Upload your document image",
    type=["jpg", "jpeg", "png"]
)


# ============================================================
# PROCESS IMAGE
# ============================================================

if uploaded_file is not None:

    # ========================================================
    # READ IMAGE
    # ========================================================

    file_bytes = np.asarray(
        bytearray(
            uploaded_file.read()
        ),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )


    # ========================================================
    # CHECK IMAGE
    # ========================================================

    if image is None:

        st.error(
            "❌ Unable to read the uploaded image."
        )

        st.stop()


    # ========================================================
    # ORIGINAL IMAGE
    # ========================================================

    st.subheader("📷 Original Image")

    st.image(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        ),
        use_container_width=True
    )


    # ========================================================
    # PROCESS DOCUMENT
    # ========================================================

    with st.spinner(
        "🔍 Detecting and processing document..."
    ):

        warped, enhanced, preview = scan_document(
            image
        )


    # ========================================================
    # DOCUMENT NOT FOUND
    # ========================================================

    if warped is None:

        st.error(
            "❌ Document not found."
        )

        st.info(
            "Try an image where the complete document "
            "is visible and the background contrasts "
            "with the document."
        )


    # ========================================================
    # DOCUMENT FOUND
    # ========================================================

    else:

        st.success(
            "✅ Document detected successfully!"
        )


        # ====================================================
        # PROCESSING RESULTS
        # ====================================================

        st.subheader("📊 Processing Results")

        col1, col2, col3 = st.columns(3)


        # ====================================================
        # DETECTION PREVIEW
        # ====================================================

        with col1:

            st.markdown(
                "### 🔍 Detection"
            )

            st.image(
                cv2.cvtColor(
                    preview,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )


        # ====================================================
        # STRAIGHTENED DOCUMENT
        # ====================================================

        with col2:

            st.markdown(
                "### 📐 Straightened"
            )

            st.image(
                cv2.cvtColor(
                    warped,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )


        # ====================================================
        # ENHANCED DOCUMENT
        # ====================================================

        with col3:

            st.markdown(
                "### 📝 Enhanced Scan"
            )

            st.image(
                enhanced,
                use_container_width=True
            )


        # ====================================================
        # DOWNLOAD SECTION
        # ====================================================

        st.divider()

        st.subheader(
            "📥 Download Your Scan"
        )

        download_col1, download_col2 = st.columns(2)


        # ====================================================
        # DOWNLOAD COLOR DOCUMENT
        # ====================================================

        with download_col1:

            st.markdown(
                "#### 📐 Color Scan"
            )

            # OpenCV uses BGR.
            # PIL/Streamlit uses RGB.

            warped_rgb = cv2.cvtColor(
                warped,
                cv2.COLOR_BGR2RGB
            )

            warped_pil = Image.fromarray(
                warped_rgb
            )

            color_buffer = io.BytesIO()

            warped_pil.save(
                color_buffer,
                format="PNG"
            )

            color_bytes = (
                color_buffer.getvalue()
            )

            st.download_button(
                label="⬇️ Download Color Scan",
                data=color_bytes,
                file_name="scanned_document_color.png",
                mime="image/png",
                use_container_width=True
            )


        # ====================================================
        # DOWNLOAD B&W DOCUMENT
        # ====================================================

        with download_col2:

            st.markdown(
                "#### 📝 Black & White Scan"
            )

            enhanced_pil = Image.fromarray(
                enhanced
            )

            enhanced_buffer = io.BytesIO()

            enhanced_pil.save(
                enhanced_buffer,
                format="PNG"
            )

            enhanced_bytes = (
                enhanced_buffer.getvalue()
            )

            st.download_button(
                label="⬇️ Download B&W Scan",
                data=enhanced_bytes,
                file_name="scanned_document_bw.png",
                mime="image/png",
                use_container_width=True
            )


        # ====================================================
        # ABOUT PROJECT
        # ====================================================

        st.divider()

        with st.expander(
            "ℹ️ About this project"
        ):

            st.write(
                """
                ### Document Scanner & Auto Crop

                This is a Computer Vision based document
                scanner.

                The application automatically detects a
                document from an uploaded photograph,
                identifies its corners, corrects perspective
                distortion, crops the document, and generates
                an enhanced black-and-white scan.

                **Computer Vision techniques used:**

                - Image preprocessing
                - Grayscale conversion
                - Gaussian Blur
                - Canny Edge Detection
                - Morphological operations
                - Contour detection
                - Convex Hull
                - Polygon approximation
                - Four-point perspective transformation
                - Adaptive thresholding

                **Project Type:**
                Computer Vision Mentorship Project
                """
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "📄 Document Scanner | "
    "Computer Vision Mentorship Project"
)