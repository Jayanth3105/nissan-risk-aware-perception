# Real-Time Context-Aware Risk Estimation for Autonomous Driving Perception

## 🚀 Overview
This project focuses on enhancing autonomous driving perception systems by introducing a lightweight, context-aware risk estimation layer on top of object detection outputs.

Developed as part of an autonomous driving research exploration, the system enables real-time prioritization of environmental hazards without requiring additional model training.

---

## 🧠 Key Idea

Traditional perception systems detect objects but do not explicitly model **risk relevance**.

This project introduces a post-perception module that:
- Interprets object detections
- Extracts contextual features
- Assigns dynamic risk levels (LOW / MEDIUM / HIGH)

👉 enabling better decision-making for downstream planning modules.

---

## ⚙️ System Pipeline

1. Input image processed using YOLOv8  
2. Extract detection outputs (bounding boxes, classes, confidence)  
3. Compute contextual features:
   - Object class (semantic importance)
   - Bounding box size (distance approximation)
   - Image position (trajectory relevance)
   - Detection confidence  
4. Apply adaptive percentile-based thresholding  
5. Output risk classification per object  

---

## 🧪 Implementation Details

- Base Model: YOLOv8  
- Language: Python  
- Dataset: KITTI (evaluation subset ~100 frames)  
- Inference Time: ~9 ms per frame  

---

## 📊 Results

- Achieved real-time performance suitable for embedded or edge systems  
- Successfully differentiated high-risk objects from low-priority detections  
- Demonstrated scene-invariant behavior using adaptive thresholding  

<img width="1242" height="375" alt="000172_risk" src="https://github.com/user-attachments/assets/a1f14afa-3a3c-4bd0-8b2e-b1b2d2c75932" />

---

## 🧠 Key Contributions

- Designed a **lightweight risk estimation layer** without retraining the base detection model  
- Engineered contextual feature extraction for real-time inference  
- Developed adaptive thresholding strategy robust across different scenes  
- Enabled integration with downstream planning systems (e.g., costmaps, decision modules)

---

## 🔧 Design Philosophy

- No additional heavy models  
- Minimal computational overhead  
- Compatible with real-time robotic systems  
- Easily integrable into existing perception pipelines  

---

## ⚠️ Limitations

- Heuristic-based risk modeling (not fully learned)  
- Limited dataset evaluation  
- Does not incorporate temporal tracking or motion prediction  

---

## 🔮 Future Work

- Integrate temporal tracking (object motion prediction)  
- Extend to multi-frame risk reasoning  
- Combine with learned risk models  
- Deploy within full autonomous navigation stack  

---

## 🎯 Relevance

- Autonomous driving perception  
- Robotics navigation systems  
- Real-time AI decision-making  
- Edge AI and embedded systems  

---

## 🧠 Tech Stack

Python • YOLOv8 • OpenCV • Computer Vision • Real-Time Systems
