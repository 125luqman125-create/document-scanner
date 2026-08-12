import cv2
import numpy as np

from perspective_utils import four_point_transform


# ============================================================
# ORDER FOUR POINTS
# ============================================================

def order_points(points):

    points = np.array(
        points,
        dtype=np.float32
    )

    rect = np.zeros(
        (4, 2),
        dtype=np.float32
    )

    s = points.sum(axis=1)

    rect[0] = points[np.argmin(s)]   # Top-left
    rect[2] = points[np.argmax(s)]   # Bottom-right

    diff = np.diff(
        points,
        axis=1
    ).reshape(-1)

    rect[1] = points[np.argmin(diff)]  # Top-right
    rect[3] = points[np.argmax(diff)]  # Bottom-left

    return rect


# ============================================================
# SHRINK POINTS
# ============================================================

def shrink_points(
    points,
    factor=0.005
):

    center = points.mean(axis=0)

    return (
        center +
        (points - center) *
        (1 - factor)
    )


# ============================================================
# CHECK QUADRILATERAL
# ============================================================

def valid_quadrilateral(
    points,
    image_area
):

    points = order_points(points)

    area = cv2.contourArea(
        points.astype(np.float32)
    )

    # Document must occupy a reasonable
    # percentage of the image.

    if area < image_area * 0.12:
        return False

    if area > image_area * 0.98:
        return False

    # Check convexity

    contour = points.reshape(
        (-1, 1, 2)
    ).astype(np.int32)

    if not cv2.isContourConvex(contour):
        return False

    # --------------------------------------------------------
    # SIDE LENGTHS
    # --------------------------------------------------------

    tl, tr, br, bl = points

    width_top = np.linalg.norm(
        tr - tl
    )

    width_bottom = np.linalg.norm(
        br - bl
    )

    height_left = np.linalg.norm(
        bl - tl
    )

    height_right = np.linalg.norm(
        br - tr
    )

    if (
        width_top < 50
        or width_bottom < 50
        or height_left < 50
        or height_right < 50
    ):
        return False

    # --------------------------------------------------------
    # DOCUMENT SHOULD NOT BE EXTREMELY THIN
    # --------------------------------------------------------

    average_width = (
        width_top +
        width_bottom
    ) / 2

    average_height = (
        height_left +
        height_right
    ) / 2

    ratio = (
        max(
            average_width,
            average_height
        )
        /
        min(
            average_width,
            average_height
        )
    )

    if ratio > 8:
        return False

    return True


# ============================================================
# BRIGHT PAGE DETECTION
# ============================================================

def find_bright_document(
    gray,
    image_area
):

    candidates = []

    # --------------------------------------------------------
    # Try several thresholds.
    #
    # This is important because lighting changes
    # from photograph to photograph.
    # --------------------------------------------------------

    thresholds = [
        120,
        130,
        140,
        150,
        160,
        170,
        180
    ]

    for threshold_value in thresholds:

        _, binary = cv2.threshold(
            gray,
            threshold_value,
            255,
            cv2.THRESH_BINARY
        )

        # Connect nearby bright regions.

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (9, 9)
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        # Examine only the largest few.

        for contour in contours[:8]:

            area = cv2.contourArea(
                contour
            )

            if area < image_area * 0.12:
                continue

            # Convex hull removes notebook-edge
            # irregularities.

            hull = cv2.convexHull(
                contour
            )

            perimeter = cv2.arcLength(
                hull,
                True
            )

            if perimeter == 0:
                continue

            # ------------------------------------------------
            # Approximate at several epsilon values.
            # ------------------------------------------------

            for epsilon_factor in np.arange(
                0.015,
                0.08,
                0.002
            ):

                epsilon = (
                    epsilon_factor *
                    perimeter
                )

                approx = cv2.approxPolyDP(
                    hull,
                    epsilon,
                    True
                )

                if len(approx) != 4:
                    continue

                points = (
                    approx.reshape(
                        4,
                        2
                    ).astype(np.float32)
                )

                if not valid_quadrilateral(
                    points,
                    image_area
                ):
                    continue

                # ------------------------------------------------
                # SCORE
                # ------------------------------------------------

                points = order_points(
                    points
                )

                polygon_mask = np.zeros(
                    gray.shape,
                    dtype=np.uint8
                )

                cv2.fillPoly(
                    polygon_mask,
                    [
                        points.astype(
                            np.int32
                        )
                    ],
                    255
                )

                mean_brightness = cv2.mean(
                    gray,
                    mask=polygon_mask
                )[0]

                document_area = cv2.contourArea(
                    points
                )

                area_ratio = (
                    document_area /
                    image_area
                )

                # Brightness is useful because
                # the notebook page is much brighter
                # than the carpet.

                score = (
                    area_ratio * 100
                    +
                    mean_brightness * 0.15
                )

                candidates.append(
                    (
                        score,
                        points,
                        threshold_value
                    )
                )

                break

    # --------------------------------------------------------
    # SELECT BEST BRIGHT DOCUMENT
    # --------------------------------------------------------

    if not candidates:
        return None

    candidates.sort(
        key=lambda x: x[0],
        reverse=True
    )

    best_score, best_points, best_threshold = (
        candidates[0]
    )

    print(
        "Bright document detected."
    )

    print(
        "Threshold:",
        best_threshold
    )

    print(
        "Score:",
        round(best_score, 2)
    )

    return best_points


# ============================================================
# EDGE BASED DOCUMENT DETECTION
# ============================================================

def find_edge_document(
    gray,
    image_area
):

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        40,
        150
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (7, 7)
    )

    edges = cv2.dilate(
        edges,
        kernel,
        iterations=1
    )

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (15, 15)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    for contour in contours[:15]:

        area = cv2.contourArea(
            contour
        )

        if area < image_area * 0.12:
            continue

        hull = cv2.convexHull(
            contour
        )

        perimeter = cv2.arcLength(
            hull,
            True
        )

        if perimeter == 0:
            continue

        for epsilon_factor in np.arange(
            0.01,
            0.08,
            0.002
        ):

            approx = cv2.approxPolyDP(
                hull,
                epsilon_factor * perimeter,
                True
            )

            if len(approx) != 4:
                continue

            points = approx.reshape(
                4,
                2
            ).astype(np.float32)

            if valid_quadrilateral(
                points,
                image_area
            ):

                return order_points(
                    points
                )

    return None


# ============================================================
# ENHANCE DOCUMENT
# ============================================================

def enhance_document(
    image
):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Improve contrast

    gray = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(gray)

    # Slight blur

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # B&W scan

    enhanced = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10
    )

    return enhanced


# ============================================================
# MAIN SCANNER
# ============================================================

def scan_document(
    image
):

    if image is None:

        return (
            None,
            None,
            None
        )

    # ========================================================
    # ORIGINAL IMAGE
    # ========================================================

    original = image.copy()

    original_height = image.shape[0]
    original_width = image.shape[1]

    # ========================================================
    # RESIZE
    # ========================================================

    target_height = 900

    ratio = (
        target_height /
        original_height
    )

    resized_width = int(
        original_width *
        ratio
    )

    resized = cv2.resize(
        image,
        (
            resized_width,
            target_height
        ),
        interpolation=cv2.INTER_AREA
    )

    # ========================================================
    # GRAYSCALE
    # ========================================================

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    image_area = (
        resized.shape[0] *
        resized.shape[1]
    )

    # ========================================================
    # METHOD 1
    #
    # BRIGHT PAGE DETECTION
    #
    # For notebook/paper on dark backgrounds,
    # this is usually better than Canny.
    # ========================================================

    document_points = find_bright_document(
        gray,
        image_area
    )

    detection_method = "BRIGHT PAGE"


    # ========================================================
    # METHOD 2
    #
    # FALLBACK TO EDGE DETECTION
    # ========================================================

    if document_points is None:

        print(
            "Bright-page detection failed."
        )

        document_points = find_edge_document(
            gray,
            image_area
        )

        detection_method = "EDGE"


    # ========================================================
    # NOTHING FOUND
    # ========================================================

    if document_points is None:

        print(
            "DOCUMENT NOT FOUND."
        )

        return (
            None,
            None,
            resized
        )


    # ========================================================
    # ORDER POINTS
    # ========================================================

    document_points = order_points(
        document_points
    )


    # ========================================================
    # VERY SMALL SHRINK
    # ========================================================

    document_points = shrink_points(
        document_points,
        factor=0.005
    )


    # ========================================================
    # PRINT COORDINATES
    # ========================================================

    print()
    print(
        "DOCUMENT FOUND!"
    )

    print(
        "Detection method:",
        detection_method
    )

    print(
        "\nDOCUMENT CORNERS:"
    )

    labels = [
        "TOP LEFT",
        "TOP RIGHT",
        "BOTTOM RIGHT",
        "BOTTOM LEFT"
    ]

    for label, point in zip(
        labels,
        document_points
    ):

        x, y = point.astype(int)

        print(
            f"{label}: X={x}, Y={y}"
        )


    # ========================================================
    # PREVIEW
    # ========================================================

    preview = resized.copy()

    polygon = document_points.astype(
        np.int32
    )

    # Green boundary

    cv2.polylines(
        preview,
        [polygon],
        True,
        (0, 255, 0),
        4
    )

    # Red corner points

    for i, point in enumerate(
        document_points
    ):

        x, y = point.astype(int)

        cv2.circle(
            preview,
            (x, y),
            9,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            preview,
            labels[i],
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            2
        )


    # ========================================================
    # CONVERT POINTS TO ORIGINAL IMAGE
    # ========================================================

    original_points = (
        document_points /
        ratio
    )


    # ========================================================
    # PERSPECTIVE TRANSFORM
    # ========================================================

    warped = four_point_transform(
        original,
        original_points
    )


    if warped is None:

        return (
            None,
            None,
            preview
        )


    # ========================================================
    # ENHANCE
    # ========================================================

    enhanced = enhance_document(
        warped
    )


    # ========================================================
    # RETURN
    # ========================================================

    return (
        warped,
        enhanced,
        preview
    )

# cd D:\Computer_Vision_Projects\document_scanner
# conda activate document_scanner
# streamlit run app.py