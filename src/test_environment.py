import cv2
import numpy as np
import os

from perspective_utils import four_point_transform


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

IMAGE_PATH = os.path.join(
    PROJECT_DIR, "dataset", "input_images", "document1.jpeg"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR, "dataset", "output_images"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. HELPER — shrink corners slightly inward
# ============================================================

def shrink_points(points, factor=0.02):
    """
    Pulls each corner point slightly toward the center.
    Helps trim background bleed that document detection
    sometimes includes around the true page edges.
    """
    center = points.mean(axis=0)
    return center + (points - center) * (1 - factor)


# ============================================================
# 3. LOAD IMAGE
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Image could not be loaded.")
    print("Path:", IMAGE_PATH)
    print("File exists:", os.path.exists(IMAGE_PATH))
    exit()

print("Image loaded successfully!")
print("Image shape:", image.shape)


# ============================================================
# 4. RESIZE FOR CONSISTENT PROCESSING
# ============================================================

orig = image.copy()
ratio = 800.0 / image.shape[0]
resized = cv2.resize(image, (int(image.shape[1] * ratio), 800))


# ============================================================
# 5. GRAYSCALE + BLUR
# ============================================================

gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)


# ============================================================
# 6. EDGE DETECTION
# ============================================================

edges = cv2.Canny(blurred, 50, 150)

edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
edges = cv2.dilate(edges, edge_kernel, iterations=2)

close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)


# ============================================================
# 7. FIND CONTOURS
# ============================================================

contours, hierarchy = cv2.findContours(
    closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

print("Total contours:", len(contours))

contours = sorted(contours, key=cv2.contourArea, reverse=True)


# ============================================================
# 8. FIND DOCUMENT (4-corner shape, using convex hull)
# ============================================================

document_contour = None

epsilon_range = np.arange(0.01, 0.15, 0.005)

for contour in contours[:10]:
    area = cv2.contourArea(contour)

    if area < 5000:
        continue

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)

    for epsilon_factor in epsilon_range:
        epsilon = epsilon_factor * perimeter
        approx = cv2.approxPolyDP(hull, epsilon, True)
        corners = len(approx)

        print(f"Area: {area:.2f} | Epsilon: {epsilon_factor:.3f} | Corners: {corners}")

        if corners == 4:
            document_contour = approx
            print()
            print("DOCUMENT FOUND!")
            print("Document area:", area)
            break

    if document_contour is not None:
        break


# ============================================================
# 8b. FALLBACK — minAreaRect if approxPolyDP never hit exactly 4
# ============================================================

if document_contour is None and len(contours) > 0:
    largest = contours[0]
    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)
    document_contour = np.array(box, dtype="int32").reshape(4, 1, 2)
    print()
    print("Using fallback: minAreaRect (approx did not converge to 4 corners)")


# ============================================================
# 9. DRAW RESULT + WARP + ENHANCE
# ============================================================

result = resized.copy()

if document_contour is not None:
    cv2.drawContours(result, [document_contour], -1, (0, 255, 0), 3)

    points = document_contour.reshape(4, 2).astype("float32")
    points = shrink_points(points, factor=0.02)   # trim background bleed

    print()
    print("DOCUMENT CORNER COORDINATES (resized image, after shrink)")
    for point in points:
        x, y = point
        print(f"X = {int(x)}, Y = {int(y)}")
        cv2.circle(result, (int(x), int(y)), 10, (0, 0, 255), -1)

    # Scale corner points back up to original full-resolution image
    points_original = points / ratio
    warped = four_point_transform(orig, points_original)

    print("Warped image shape:", warped.shape)

    cv2.imwrite(os.path.join(OUTPUT_DIR, "warped.jpg"), warped)
    print()
    print("Perspective-corrected image saved as warped.jpg")

    # --------------------------------------------------------
    # IMAGE ENHANCEMENT — black & white "scanned" look
    # --------------------------------------------------------

    enhanced_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    enhanced_bw = cv2.adaptiveThreshold(
        enhanced_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        25,
        15
    )

    cv2.imwrite(os.path.join(OUTPUT_DIR, "enhanced.jpg"), enhanced_bw)
    print("Enhanced (black & white) image saved as enhanced.jpg")

else:
    print()
    print("DOCUMENT NOT FOUND.")


# ============================================================
# 10. SAVE INTERMEDIATE RESULTS
# ============================================================

cv2.imwrite(os.path.join(OUTPUT_DIR, "gray.jpg"), gray)
cv2.imwrite(os.path.join(OUTPUT_DIR, "edges.jpg"), edges)
cv2.imwrite(os.path.join(OUTPUT_DIR, "closed.jpg"), closed)
cv2.imwrite(os.path.join(OUTPUT_DIR, "document_detection.jpg"), result)

print()
print("Processing images saved successfully!")