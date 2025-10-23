# Needle Detection in Surgical Procedures

A computer vision project for detecting surgical needles in laparoscopic procedures using deep learning models.

## 🎯 Project Overview

This project implements needle detection using two state-of-the-art object detection models:
- **YOLOv11n** - Fast, lightweight model optimized for real-time detection
- **Faster R-CNN** - High-precision model for accurate detection

## 📊 Performance Results

| Model | mAP@0.5 | Precision | Recall | Model Size | Inference Speed |
|-------|---------|-----------|--------|------------|-----------------|
| YOLOv11n | 4.44% | 0.28% | 83.3% | 5.5MB | 29.3ms |
| Faster R-CNN | 25.0% | 25.0% | 14.3% | ~100MB | ~200ms |

## 🏆 Key Findings

- **YOLOv11n**: Best for real-time applications with high recall (83.3%)
- **Faster R-CNN**: Best for high-precision applications (25% precision)
- **Winner**: YOLOv11n overall due to efficiency and safety (high recall)

## 📁 Project Structure

```
├── data/
│   ├── annotations/          # Pascal VOC XML annotations
│   ├── sample_frames/        # Sample frames for annotation
│   └── yolo_dataset/         # YOLO format dataset
├── models/
│   ├── faster_rcnn/          # Faster R-CNN models
│   └── yolo11n/             # YOLOv11n models
├── utils/
│   ├── video_processing.py   # Video download and frame extraction
│   └── dataset_loader.py     # Dataset utilities
├── train_frcnn.py           # Faster R-CNN training script
├── train_yolov9n.py         # YOLOv11n training script
└── performance_comparison.py # Model comparison analysis
```

## 🚀 Quick Start

### 1. Environment Setup
```bash
conda create -n needle_detection python=3.11
conda activate needle_detection
pip install -r requirements.txt
```

### 2. Download Video and Extract Frames
```bash
python demo_extract_frames.py
```

### 3. Train Models
```bash
# Train YOLOv11n (recommended)
python train_yolov9n.py

# Train Faster R-CNN
python train_frcnn.py
```

### 4. Compare Performance
```bash
python performance_comparison.py
```

## 📊 Dataset

- **Source**: YouTube surgical video (time range: 32:50 to 41:52)
- **Frames**: 1,161 extracted frames
- **Annotated**: 29 frames with needle bounding boxes
- **Format**: Pascal VOC XML annotations
- **Tool**: Annotated using makesense.ai

## 🎯 Model Selection Guide

### Choose YOLOv11n if:
- ✅ Real-time processing is critical
- ✅ Model size matters (mobile/edge deployment)
- ✅ Missing needles is worse than false alarms
- ✅ Fast inference is required

### Choose Faster R-CNN if:
- ✅ High precision is critical
- ✅ False alarms are problematic
- ✅ Computational resources are abundant
- ✅ Accuracy over speed is preferred

## 🔧 Technical Details

### YOLOv11n Configuration
- **Architecture**: YOLOv11n (latest version)
- **Input Size**: 640x640
- **Parameters**: 2.58M
- **Training**: 17 epochs (early stopping)
- **Optimizer**: AdamW

### Faster R-CNN Configuration
- **Backbone**: ResNet50-FPN
- **Parameters**: ~40M
- **Training**: 3 epochs
- **Optimizer**: SGD

## 📈 Results Analysis

### YOLOv11n Strengths:
- Excellent Recall (83.3%) - Rarely misses needles
- Very fast inference (29.3ms)
- Small model size (5.5MB)
- Efficient training (1.59 minutes)

### YOLOv11n Weaknesses:
- Low Precision (0.28%) - Many false positives
- Low mAP@0.5 (4.44%) - Overall detection accuracy

### Faster R-CNN Strengths:
- Higher Precision (25%) - Fewer false positives
- Higher mAP@0.5 (25%) - Better overall accuracy

### Faster R-CNN Weaknesses:
- Lower Recall (14.3%) - Misses many needles
- Slower inference (~200ms)
- Larger model size (~100MB)

## 🚀 Future Improvements

1. **Dataset Expansion**: Annotate more frames (target: 200-500)
2. **Data Augmentation**: Improve model robustness
3. **Hyperparameter Tuning**: Optimize model performance
4. **Post-processing**: Add temporal consistency checks
5. **Real-time Pipeline**: Implement live video processing

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@misc{needle_detection_2024,
  title={Needle Detection in Surgical Procedures: A Comparative Study of YOLOv11n vs Faster R-CNN},
  author={Your Name},
  year={2024},
  url={https://github.com/chandrad/needle-detection}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Contact

- GitHub: [@chandrad](https://github.com/chandrad)
- Twitter: [@sekhardrona](https://twitter.com/sekhardrona)

---

**Note**: This project is for research and educational purposes. Always consult with medical professionals before using in clinical settings.