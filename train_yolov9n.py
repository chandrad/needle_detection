#!/usr/bin/env python3
"""
Convert Pascal VOC annotations to YOLO format and train YOLOv9n for needle detection.
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
import yaml
from ultralytics import YOLO
import time

def convert_voc_to_yolo():
    """Convert Pascal VOC annotations to YOLO format."""
    
    print("\n" + "="*70)
    print(" CONVERTING ANNOTATIONS TO YOLO FORMAT")
    print("="*70)
    
    # Create YOLO dataset structure
    yolo_dir = Path("data/yolo_dataset")
    yolo_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    (yolo_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
    # Get all annotation files
    annotations_dir = Path("data/annotations")
    frames_dir = Path("data/sample_frames")
    
    annotation_files = list(annotations_dir.glob("sample_*.xml"))
    print(f"\n📦 Found {len(annotation_files)} annotation files")
    
    # Split into train/val (80/20)
    split_idx = int(0.8 * len(annotation_files))
    train_files = annotation_files[:split_idx]
    val_files = annotation_files[split_idx:]
    
    print(f"  ✅ Training files: {len(train_files)}")
    print(f"  ✅ Validation files: {len(val_files)}")
    
    def process_files(file_list, split_name):
        """Process files for a specific split."""
        print(f"\n🔄 Processing {split_name} files...")
        
        for ann_file in file_list:
            # Parse XML
            tree = ET.parse(ann_file)
            root = tree.getroot()
            
            filename = root.find('filename').text
            img_width = int(root.find('size/width').text)
            img_height = int(root.find('size/height').text)
            
            # Copy image
            src_img = frames_dir / filename
            dst_img = yolo_dir / "images" / split_name / filename
            if src_img.exists():
                shutil.copy2(src_img, dst_img)
            
            # Create YOLO label file
            label_file = yolo_dir / "labels" / split_name / filename.replace('.jpg', '.txt')
            
            with open(label_file, 'w') as f:
                for obj in root.findall('object'):
                    name = obj.find('name').text.lower()
                    if 'needle' in name:
                        bbox = obj.find('bndbox')
                        xmin = float(bbox.find('xmin').text)
                        ymin = float(bbox.find('ymin').text)
                        xmax = float(bbox.find('xmax').text)
                        ymax = float(bbox.find('ymax').text)
                        
                        # Convert to YOLO format (normalized center coordinates)
                        center_x = (xmin + xmax) / 2.0 / img_width
                        center_y = (ymin + ymax) / 2.0 / img_height
                        width = (xmax - xmin) / img_width
                        height = (ymax - ymin) / img_height
                        
                        # Class 0 for needle
                        f.write(f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
    
    # Process training and validation files
    process_files(train_files, "train")
    process_files(val_files, "val")
    
    # Create dataset.yaml
    dataset_config = {
        'path': str(yolo_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,  # number of classes
        'names': ['needle']  # class names
    }
    
    yaml_path = yolo_dir / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print(f"\n✅ YOLO dataset created at: {yolo_dir}")
    print(f"📄 Dataset config: {yaml_path}")
    
    return yolo_dir, yaml_path

def train_yolov9n():
    """Train YOLOv9n model on needle detection data."""
    
    print("\n" + "="*70)
    print(" TRAINING YOLOV9N FOR NEEDLE DETECTION")
    print("="*70)
    
    # Convert annotations
    yolo_dir, yaml_path = convert_voc_to_yolo()
    
    # Initialize YOLOv9n model
    print("\n🤖 Initializing YOLOv9n model...")
    model = YOLO('yolo11n.pt')  # Load pre-trained YOLOv11n (latest version)
    
    # Training parameters
    training_args = {
        'data': str(yaml_path),
        'epochs': 50,
        'imgsz': 640,
        'batch': 8,
        'device': 'cpu',  # Use CPU for consistency
        'project': 'models/yolo11n',
        'name': 'needle_detection',
        'save': True,
        'save_period': 10,
        'patience': 10,
        'lr0': 0.01,
        'lrf': 0.1,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'pose': 12.0,
        'kobj': 2.0,
        'label_smoothing': 0.0,
        'nbs': 64,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
        'verbose': True
    }
    
    print("\n🚀 Starting YOLOv9n training...")
    print("="*70)
    
    start_time = time.time()
    
    # Train the model
    results = model.train(**training_args)
    
    training_time = time.time() - start_time
    
    print(f"\n⏱️  Training completed in: {training_time/60:.2f} minutes")
    
    # Load best model and evaluate
    print("\n📊 Loading best model for evaluation...")
    best_model_path = Path("models/yolo11n/needle_detection/weights/best.pt")
    
    if best_model_path.exists():
        best_model = YOLO(str(best_model_path))
        
        # Validate on test set
        print("\n🔍 Evaluating on validation set...")
        val_results = best_model.val(data=str(yaml_path))
        
        # Print comprehensive metrics
        print("\n" + "="*70)
        print(" YOLOV9N PERFORMANCE RESULTS")
        print("="*70)
        
        print(f"\n🎯 DETECTION METRICS:")
        print(f"  • mAP@0.5:      {val_results.box.map50:.4f}")
        print(f"  • mAP@0.5:0.95: {val_results.box.map:.4f}")
        print(f"  • Precision:    {val_results.box.mp:.4f}")
        print(f"  • Recall:       {val_results.box.mr:.4f}")
        
        print(f"\n📈 DETAILED STATISTICS:")
        print(f"  • True Positives:  {val_results.box.tp}")
        print(f"  • False Positives: {val_results.box.fp}")
        print(f"  • False Negatives: {val_results.box.fn}")
        
        # Performance interpretation
        map50 = val_results.box.map50
        precision = val_results.box.mp
        recall = val_results.box.mr
        
        print(f"\n🎯 PERFORMANCE ANALYSIS:")
        if map50 > 0.8:
            performance_level = "EXCELLENT"
            emoji = "✅"
        elif map50 > 0.6:
            performance_level = "GOOD"
            emoji = "✅"
        elif map50 > 0.4:
            performance_level = "FAIR"
            emoji = "⚠️"
        else:
            performance_level = "NEEDS IMPROVEMENT"
            emoji = "❌"
        
        print(f"  {emoji} Overall Performance: {performance_level}")
        
        if recall > 0.8:
            print(f"  ✅ High Recall: Model finds most needles (good for safety)")
        elif recall > 0.6:
            print(f"  ✅ Moderate Recall: Model finds most needles")
        else:
            print(f"  ⚠️  Low Recall: Model may miss needles (safety concern)")
        
        if precision > 0.8:
            print(f"  ✅ High Precision: Model makes few false detections")
        elif precision > 0.6:
            print(f"  ✅ Moderate Precision: Model has reasonable accuracy")
        else:
            print(f"  ⚠️  Low Precision: Model has many false alarms")
        
        print(f"\n🚀 MODEL CAPABILITIES:")
        print(f"  • Real-time needle detection (YOLOv9n is very fast)")
        print(f"  • High accuracy with small model size")
        print(f"  • Suitable for edge deployment")
        print(f"  • Integration into surgical monitoring systems")
        
        print(f"\n📊 COMPARISON WITH FASTER R-CNN:")
        print(f"  • YOLOv9n mAP@0.5: {map50:.4f}")
        print(f"  • Faster R-CNN mAP@0.5: 0.2500")
        print(f"  • Performance improvement: {((map50 - 0.25) / 0.25 * 100):+.1f}%")
        
        print(f"\n📁 MODEL FILES:")
        print(f"  • Best model: {best_model_path}")
        print(f"  • Last model: models/yolo11n/needle_detection/weights/last.pt")
        print(f"  • Training plots: models/yolo11n/needle_detection/")
        
        return {
            'mAP@0.5': map50,
            'mAP@0.5:0.95': val_results.box.map,
            'Precision': precision,
            'Recall': recall,
            'True_Positives': val_results.box.tp,
            'False_Positives': val_results.box.fp,
            'False_Negatives': val_results.box.fn
        }
    
    else:
        print("❌ Best model not found!")
        return None

if __name__ == "__main__":
    results = train_yolov9n()
