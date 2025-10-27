#!/usr/bin/env python3
import os, cv2, glob, numpy as np

# ======== CHỈNH THAM SỐ TẠI ĐÂY =========
IMG_DIR  = r"C:\RunPython\picture"            # thư mục ảnh đầu vào
OUT_DIR  = r"C:\RunPython\autolabel_yolo"     # nơi lưu labels + ảnh preview
MIN_RAD  = 2    # bán kính nhỏ nhất (px) cho HoughCircles
MAX_RAD  = 35   # bán kính lớn nhất (px) cho HoughCircles
CONF     = 0.9  # "độ tự tin" giả định khi ghi nhãn (không bắt buộc với YOLO)
AREA_MIN = 68   # diện tích bbox tối thiểu (px^2) khi dùng contours
CIRC_MIN = 0.45  # ngưỡng độ tròn (4πA/P^2) tối thiểu khi dùng contours
# ========================================

os.makedirs(OUT_DIR, exist_ok=True)
LBL_DIR = os.path.join(OUT_DIR, "labels")
PREV_DIR= os.path.join(OUT_DIR, "preview")
os.makedirs(LBL_DIR, exist_ok=True)
os.makedirs(PREV_DIR, exist_ok=True)

def to_yolo_bbox(x1, y1, x2, y2, W, H):
    w = x2 - x1
    h = y2 - y1
    xc = x1 + w/2
    yc = y1 + h/2
    return xc/W, yc/H, w/W, h/H

def enhance(img):
    # tiền xử lý: CLAHE + blur nhẹ để nổi biên bong bóng
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (3,3), 0)
    return blur

def detect_hough(blur):
    # HoughCircles nhạy với viền tròn rõ
    # Thử 2 ngưỡng param1/param2; chỉnh nếu bắt thiếu/thừa
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=6,
        param1=80, param2=15, minRadius=MIN_RAD, maxRadius=MAX_RAD
    )
    return circles

def detect_contours(blur):
    # Adaptive threshold + morphology → contours
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 21, 5)
    thr = cv2.medianBlur(thr, 3)
    kernel = np.ones((3,3), np.uint8)
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)

    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < AREA_MIN: 
            continue
        perim = cv2.arcLength(c, True)
        if perim <= 0:
            continue
        circularity = 4*np.pi*area/(perim*perim)
        if circularity < CIRC_MIN:
            continue
        x,y,w,h = cv2.boundingRect(c)
        boxes.append((x,y,x+w,y+h))
    return boxes, thr

def process_one(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return 0
    H, W = img.shape[:2]
    blur = enhance(img)

    labels = []

    # 1) Hough
    circles = detect_hough(blur)
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            x1, y1 = max(0, x-r), max(0, y-r)
            x2, y2 = min(W, x+r), min(H, y+r)
            xc, yc, ww, hh = to_yolo_bbox(x1, y1, x2, y2, W, H)
            labels.append((0, xc, yc, ww, hh))
    else:
        # 2) Fallback: Contours
        boxes, thr = detect_contours(blur)
        for (x1,y1,x2,y2) in boxes:
            xc, yc, ww, hh = to_yolo_bbox(x1, y1, x2, y2, W, H)
            labels.append((0, xc, yc, ww, hh))

    # ghi YOLO txt
    base = os.path.splitext(os.path.basename(img_path))[0]
    txt_path = os.path.join(LBL_DIR, base + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for cid, xc, yc, w, h in labels:
            f.write(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    # ảnh preview để bạn QA nhanh
    vis = img.copy()
    for cid, xc, yc, w, h in labels:
        x1 = int((xc - w/2) * W); y1 = int((yc - h/2) * H)
        x2 = int((xc + w/2) * W); y2 = int((yc + h/2) * H)
        cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 1)
    cv2.imwrite(os.path.join(PREV_DIR, base + "_vis.jpg"), vis)

    return len(labels)

def main():
    exts = (".jpg",".jpeg",".png")
    imgs = []
    for e in exts:
        imgs += glob.glob(os.path.join(IMG_DIR, f"*{e}"))
    imgs = sorted(imgs)
    total_boxes = 0
    for i, p in enumerate(imgs, 1):
        n = process_one(p)
        total_boxes += n
        if i % 50 == 0:
            print(f"...{i}/{len(imgs)} images, total boxes={total_boxes}")
    print(f"✅ Done. Images={len(imgs)}, Boxes={total_boxes}")
    print(f"Labels: {LBL_DIR}")
    print(f"Preview: {PREV_DIR}")

if __name__ == "__main__":
    main()
