import os
import math
import time
import cv2
import numpy as np
from ultralytics import YOLO


# I only use a subset of images to keep experiments fast
NUM_IMAGES = 100

# I ignore low confidence detections to reduce noise
CONF_THRES = 0.25

# I took off other classes like plants anmd boards, more to concentrate on road users
TARGET_CLASSES = {0, 1, 2, 3}  # person, bicycle, car, motorcycle


def get_images(folder, limit):
    """I collect a small subset of images from the dataset which i downloaded from kitty"""
    exts = {".jpg", ".jpeg", ".png"}
    files = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]
    files.sort()
    return [os.path.join(folder, f) for f in files[:limit]]


def calculate_risk(cls_id, box, conf, img_shape):
    """
    My idea here is simple:
    instead of just detecting objects, I try to estimate how risky each object is.
    """

    h, w = img_shape[:2]
    x1, y1, x2, y2 = box

    # I assume pedestrians are the most critical, then vehicles so
    if cls_id == 0:
        base = 1.0
        name = "person"
    elif cls_id == 2:
        base = 0.75
        name = "car"
    elif cls_id == 1:
        base = 0.7
        name = "bicycle"
    elif cls_id == 3:
        base = 0.7
        name = "motorcycle"
    else:
        base = 0.4
        name = "other"

    # Using bounding box size as a rough estimate of distance
    area = max(0.0, (x2 - x1) * (y2 - y1))
    img_area = float(w * h)
    size_term = min(1.0, (area / img_area) * 4.0)

    # I flt objects near the image center are more relevant to the ego path
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    max_dist = math.hypot(w / 2.0, h / 2.0)
    dist = math.hypot(cx - w / 2.0, cy - h / 2.0)
    center_term = 1.0 - min(1.0, dist / max_dist)

    # redducing the impact of confidence to avoid overfitting to model certainty
    conf_term = conf ** 0.5

    # Combining all factors with simple weights
    score = (
        0.4 * base +
        0.3 * center_term +
        0.2 * size_term +
        0.1 * conf_term
    )

    # amplyfyied cases where the object is both close and centered
    score *= (0.5 + center_term * size_term)

    # I approximated road vs background using vertical position
    if cy > h * 0.6:
        score *= 1.35
    else:
        score *= 0.7

    # I enforced a safety rule: close pedestrians in front should always be high risk
    if cls_id == 0 and cy > h * 0.6 and size_term > 0.15:
        score = max(score, 0.7)

    return score, name


def draw_box(img, box, label, risk, score):
    """I draw bounding boxes and risk labels for visualization"""
    x1, y1, x2, y2 = map(int, box)

    if risk == "HIGH":
        color = (0, 0, 255)
    elif risk == "MEDIUM":
        color = (0, 165, 255)
    else:
        color = (0, 255, 0)

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    text = f"{label} | {risk} | {score:.2f}"
    cv2.putText(img, text, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    img_dir = os.path.join(root, "data", "kitti", "images", "val")
    out_dir = os.path.join(root, "results", "risk_aware")
    os.makedirs(out_dir, exist_ok=True)

    # loaded a pretrained YOLO model instead of training from scratch
    model = YOLO(os.path.join(root, "yolov8n.pt"))

    img_list = get_images(img_dir, NUM_IMAGES)
    names = model.names if hasattr(model, "names") else {}

    all_scores = []
    cache = []

    total_time = 0
    total_images = 0

    #compute scores (no drawing yet)
    for path in img_list:
        img = cv2.imread(path)
        if img is None:
            continue

        t1 = time.time()
        res = model.predict(path, conf=CONF_THRES, verbose=False)
        t2 = time.time()

        total_time += (t2 - t1) * 1000
        total_images += 1

        detections = []
        result = res[0]

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())

                # ignore irrelevant object classes
                if cls_id not in TARGET_CLASSES:
                    continue

                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf.item())

                score, label = calculate_risk(cls_id, xyxy, conf, img.shape)
                all_scores.append(score)

                detections.append((xyxy, conf, cls_id, label, score))

        cache.append((path, img, detections))

    # computed thresholds based on score distribution instead of fixed values
    if len(all_scores) > 0:
        high_th = np.percentile(all_scores, 80)
        med_th = np.percentile(all_scores, 50)
    else:
        high_th, med_th = 0.6, 0.4

    print("\nAdaptive thresholds:")
    print(f"HIGH >= {high_th:.2f}")
    print(f"MEDIUM >= {med_th:.2f}\n")

    def classify(score):
        if score >= high_th:
            return "HIGH"
        elif score >= med_th:
            return "MEDIUM"
        return "LOW"

    # I drew and save results
    risk_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}

    for path, img, detections in cache:
        for xyxy, conf, cls_id, label, score in detections:
            category = classify(score)
            risk_counts[category] += 1

            label_name = names.get(cls_id, label)
            draw_box(img, xyxy, label_name, category, score)

        base = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, f"{base}_risk.png")
        cv2.imwrite(out_path, img)

    avg_time = total_time / total_images if total_images > 0 else 0

    print("\n=== Summary ===")
    print(f"Images processed : {total_images}")
    print(f"Avg inference   : {avg_time:.2f} ms")
    print(f"LOW   : {risk_counts['LOW']}")
    print(f"MEDIUM: {risk_counts['MEDIUM']}")
    print(f"HIGH  : {risk_counts['HIGH']}")


if __name__ == "__main__":
    main()