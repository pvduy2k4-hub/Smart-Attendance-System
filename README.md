# Smart Attendance System using Face Recognition

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Flask](https://img.shields.io/badge/Flask-Web%20Application-black)
![License](https://img.shields.io/badge/License-MIT-green)

An intelligent real-time attendance system based on deep learning face recognition. The system integrates face detection, face alignment, feature extraction, and identity verification to automatically record attendance through a webcam.

<p align="center">
  <img src="docs/architecture.png" width="850">
</p>

---

## Overview

This project presents a real-time facial recognition attendance system developed as an undergraduate thesis. The system combines modern computer vision techniques with deep metric learning to achieve highly accurate and efficient face recognition.

The recognition pipeline consists of:

- Face Detection using **InsightFace (Buffalo_L)**
- Face Alignment
- Feature Extraction using **ResNet50 + ArcFace Loss**
- Face Embedding Matching using Cosine Similarity
- Automatic Attendance Recording
- Flask-based Web Interface

The proposed system achieves high recognition accuracy while maintaining real-time performance in practical attendance scenarios.

---

## Features

- Real-time face recognition
- Automatic attendance recording
- High recognition accuracy
- Face alignment before recognition
- Cosine similarity matching
- Unknown face detection
- Flask web interface
- Easy database rebuilding
- Modular project structure

---

## Project Structure

```text
Smart-Attendance-System/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── app/
├── database/
├── docs/
├── models/
├── static/
├── templates/
├── training/
└── utils/
```