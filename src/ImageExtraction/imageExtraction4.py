# zooms in visually to focus on images
import fitz  # PyMuPDF
import cv2
import numpy as np
import os

pdf_path = r"D:\PDFExtraction\data\DigitalPDF2.pdf"
output_root = r"D:\PDFExtraction\result\imageExtraction4_output"
visual_zoom = 1.5  

os.makedirs(output_root, exist_ok=True)
pdf = fitz.open(pdf_path)

# ============================================================
# Render zoomed crop of the page
# ============================================================
def render_zoomed_page(page, render_zoom=5.0, visual_zoom=visual_zoom, offset_x=0.0, offset_y=0.0):
    """
    Render only the central portion of a page, visually zooming into it.
    Everything returned from this function becomes the detection image.
    """
    matrix = fitz.Matrix(render_zoom, render_zoom)
    rect = page.rect
    width, height = rect.width, rect.height

    # crop scale
    crop_ratiow = 1.0 / (visual_zoom + 0.25)
    crop_ratioh = 1.0 / (visual_zoom)
    crop_w = width * crop_ratiow
    crop_h = height * crop_ratioh

    # centered crop, with optional offsets
    x0 = (width - crop_w) / 2 + offset_x * width
    y0 = (height - crop_h) / 2 + offset_y * height
    clip_rect = fitz.Rect(x0, y0, x0 + crop_w, y0 + crop_h)

    # render only clipped region
    pix = page.get_pixmap(matrix=matrix, clip=clip_rect, alpha=False)
    return pix


print(f"📘 Processing scanned PDF: '{os.path.basename(pdf_path)}' ({len(pdf)} pages)")

# ============================================================
# Main page loop
# ============================================================
for page_index in range(len(pdf)):
    page = pdf.load_page(page_index)
    page_folder = os.path.join(output_root, f"page_{page_index + 1}")
    os.makedirs(page_folder, exist_ok=True)

    # --------------------------------------------------------
    # Step 1: Render zoomed portion
    # --------------------------------------------------------
    pix = render_zoomed_page(page, render_zoom=5.0, visual_zoom=visual_zoom)
    render_path = os.path.join(page_folder, "page_render.png")
    pix.save(render_path)
    print(f"\n📄 Saved zoomed (2×) render for page {page_index + 1}: {render_path}")

    # --------------------------------------------------------
    # Step 2: Load the zoomed image (entire extraction is from this only)
    # --------------------------------------------------------
    img = cv2.imread(render_path)

    # Handle alpha if present
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        35, 15
    )

    # Morph close to join lines/drawings
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    # --------------------------------------------------------
    # Step 3: Detect contours on ZOOMED IMAGE only
    # --------------------------------------------------------
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    split_folder = os.path.join(page_folder, "split_drawings")
    os.makedirs(split_folder, exist_ok=True)

    subdrawing_count = 0
    h_img, w_img = img.shape[:2]  # ZOOMED IMAGE dimensions

    # sort contours top-to-bottom → left-to-right
    def contour_centroid(cnt):
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            return (0, 0)
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

    contours_sorted = sorted(
        contours,
        key=lambda c: contour_centroid(c)[1] * 10000 + contour_centroid(c)[0]
    )

    # --------------------------------------------------------
    # Step 4: Crop bounding boxes from ZOOMED IMAGE only
    # --------------------------------------------------------
    for i, cnt in enumerate(contours_sorted):
        x, y, w, h = cv2.boundingRect(cnt)

        # ignore noise
        if w < 300 or h < 300:
            continue

        margin = 40
        x1 = max(x - margin, 0)
        y1 = max(y - margin, 0)
        x2 = min(x + w + margin, w_img)
        y2 = min(y + h + margin, h_img)

        crop = img[y1:y2, x1:x2]

        crop_filename = os.path.join(split_folder, f"subdrawing_{i+1}.png")
        cv2.imwrite(crop_filename, crop)
        subdrawing_count += 1

    print(f"✔ Found and saved {subdrawing_count} sub-drawings for page {page_index + 1}")

pdf.close()
print(f"\n🎉 Zoomed scanned PDF extraction complete!\nAll results saved in: {output_root}")
