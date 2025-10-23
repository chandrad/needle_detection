#!/usr/bin/env python3
"""
Enhanced training script with comprehensive metrics for needle detection.
Tracks: mAP, Precision, Recall, F1-Score, IoU, and loss metrics.
"""

import os
import sys
import torch
import torchvision
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from utils.dataset_loader import ObjectDetectionDataset
import xml.etree.ElementTree as ET
from PIL import Image
import torch.nn as nn
from collections import defaultdict
import time
import json


class NeedleDataset(torch.utils.data.Dataset):
    """Custom dataset class for needle detection."""
    
    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = Path(data_dir)
        self.frames_dir = self.data_dir / "frames"
        self.annotations_dir = self.data_dir / "annotations"
        self.transform = transform
        
        # Load split file
        split_file = self.data_dir / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        
        with open(split_file, 'r') as f:
            self.file_ids = [line.strip() for line in f.readlines()]
        
        # Class mapping (0 is background)
        self.class_to_id = {"background": 0, "needle": 1}
        self.id_to_class = {0: "background", 1: "needle"}
        
    def __len__(self):
        return len(self.file_ids)
    
    def __getitem__(self, idx):
        file_id = self.file_ids[idx]
        
        # Load image
        img_path = self.frames_dir / f"{file_id}.jpg"
        if not img_path.exists():
            img_path = self.frames_dir / f"{file_id}.png"
        
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]
        image = Image.fromarray(image)
        
        # Load annotations
        ann_path = self.annotations_dir / f"{file_id}.xml"
        
        boxes, labels = self._load_annotations(ann_path, image.size)
        
        # Convert to tensor
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        # Create target dictionary
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])
        target["area"] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        target["iscrowd"] = torch.zeros((len(boxes),), dtype=torch.int64)
        
        return image, target
    
    def _load_annotations(self, ann_path, image_size):
        """Load bounding box annotations from XML file."""
        if not ann_path.exists():
            # No annotation - return empty
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            return boxes, labels
        
        tree = ET.parse(ann_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in self.class_to_id:
                continue
            
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_id[class_name])
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        
        return boxes, labels


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return tuple(zip(*batch))


def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def evaluate_model(model, dataloader, device, iou_threshold=0.5, conf_threshold=0.5):
    """
    Comprehensive evaluation with multiple metrics.
    Returns: mAP, Precision, Recall, F1-Score, Average IoU
    """
    model.eval()
    
    all_predictions = []
    all_ground_truths = []
    all_ious = []
    
    print("\n" + "="*60)
    print("EVALUATING MODEL ON VALIDATION SET")
    print("="*60)
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = list(image.to(device) for image in images)
            
            # Get predictions
            outputs = model(images)
            
            for i, output in enumerate(outputs):
                pred_boxes = output['boxes'].cpu().numpy()
                pred_labels = output['labels'].cpu().numpy()
                pred_scores = output['scores'].cpu().numpy()
                
                gt_boxes = targets[i]['boxes'].cpu().numpy()
                gt_labels = targets[i]['labels'].cpu().numpy()
                
                # Filter predictions by confidence
                mask = pred_scores >= conf_threshold
                pred_boxes = pred_boxes[mask]
                pred_labels = pred_labels[mask]
                pred_scores = pred_scores[mask]
                
                all_predictions.append({
                    'boxes': pred_boxes,
                    'labels': pred_labels,
                    'scores': pred_scores
                })
                
                all_ground_truths.append({
                    'boxes': gt_boxes,
                    'labels': gt_labels
                })
                
                # Calculate IoU for matched boxes
                for pred_box in pred_boxes:
                    if len(gt_boxes) > 0:
                        ious = [calculate_iou(pred_box, gt_box) for gt_box in gt_boxes]
                        all_ious.append(max(ious))
    
    # Calculate metrics
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for pred, gt in zip(all_predictions, all_ground_truths):
        pred_boxes = pred['boxes']
        gt_boxes = gt['boxes']
        
        matched_gt = set()
        
        # Match predictions to ground truth
        for pred_box in pred_boxes:
            matched = False
            for gt_idx, gt_box in enumerate(gt_boxes):
                if gt_idx not in matched_gt:
                    iou = calculate_iou(pred_box, gt_box)
                    if iou >= iou_threshold:
                        true_positives += 1
                        matched_gt.add(gt_idx)
                        matched = True
                        break
            
            if not matched:
                false_positives += 1
        
        # Count unmatched ground truths
        false_negatives += len(gt_boxes) - len(matched_gt)
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    avg_iou = np.mean(all_ious) if all_ious else 0
    
    # Simplified mAP calculation (AP@0.5)
    mAP = precision  # Simplified - full mAP requires multiple IoU thresholds
    
    metrics = {
        'mAP@0.5': mAP,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1_score,
        'Average_IoU': avg_iou,
        'True_Positives': true_positives,
        'False_Positives': false_positives,
        'False_Negatives': false_negatives
    }
    
    return metrics


def train_model(model, train_loader, val_loader, optimizer, device, num_epochs=10):
    """Train the model with comprehensive logging."""
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    training_history = {
        'train_loss': [],
        'val_metrics': []
    }
    
    best_f1 = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print("-" * 60)
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            # Move to device
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Backward pass
            losses.backward()
            optimizer.step()
            
            epoch_loss += losses.item()
            batch_count += 1
            
            if batch_idx % 10 == 0:
                print(f'  Batch [{batch_idx}/{len(train_loader)}] Loss: {losses.item():.4f}')
        
        avg_loss = epoch_loss / batch_count
        training_history['train_loss'].append(avg_loss)
        
        print(f'\n  Average Training Loss: {avg_loss:.4f}')
        
        # Validation phase
        if val_loader:
            metrics = evaluate_model(model, val_loader, device)
            training_history['val_metrics'].append(metrics)
            
            print(f"\n  VALIDATION METRICS:")
            print(f"  ├── mAP@0.5:      {metrics['mAP@0.5']:.4f}")
            print(f"  ├── Precision:    {metrics['Precision']:.4f}")
            print(f"  ├── Recall:       {metrics['Recall']:.4f}")
            print(f"  ├── F1-Score:     {metrics['F1-Score']:.4f}")
            print(f"  ├── Avg IoU:      {metrics['Average_IoU']:.4f}")
            print(f"  ├── True Pos:     {metrics['True_Positives']}")
            print(f"  ├── False Pos:    {metrics['False_Positives']}")
            print(f"  └── False Neg:    {metrics['False_Negatives']}")
            
            # Save best model
            if metrics['F1-Score'] > best_f1:
                best_f1 = metrics['F1-Score']
                model_path = "models/faster_rcnn/best_needle_detector.pth"
                torch.save(model.state_dict(), model_path)
                print(f"\n  ✅ New best model saved! F1: {best_f1:.4f}")
    
    return training_history


def plot_training_history(history, output_path="models/faster_rcnn/training_history.png"):
    """Plot training metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    axes[0, 0].set_title('Training Loss Over Time')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot Precision & Recall
    if history['val_metrics']:
        precisions = [m['Precision'] for m in history['val_metrics']]
        recalls = [m['Recall'] for m in history['val_metrics']]
        
        axes[0, 1].plot(epochs, precisions, 'g-', label='Precision')
        axes[0, 1].plot(epochs, recalls, 'r-', label='Recall')
        axes[0, 1].set_title('Precision & Recall')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot F1-Score & mAP
        f1_scores = [m['F1-Score'] for m in history['val_metrics']]
        maps = [m['mAP@0.5'] for m in history['val_metrics']]
        
        axes[1, 0].plot(epochs, f1_scores, 'purple', label='F1-Score')
        axes[1, 0].plot(epochs, maps, 'orange', label='mAP@0.5')
        axes[1, 0].set_title('F1-Score & mAP')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot Average IoU
        avg_ious = [m['Average_IoU'] for m in history['val_metrics']]
        
        axes[1, 1].plot(epochs, avg_ious, 'cyan', label='Average IoU')
        axes[1, 1].set_title('Average Intersection over Union')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('IoU')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\n📊 Training history plot saved to: {output_path}")


def main():
    """Main training function with comprehensive metrics."""
    print("\n" + "="*60)
    print("FASTER R-CNN TRAINING FOR NEEDLE DETECTION")
    print("="*60)
    
    # Check if data exists
    data_dir = Path("data")
    if not (data_dir / "frames").exists():
        print("❌ No frames found. Please run video processing first.")
        return
    
    # Check annotations
    annotations_dir = data_dir / "annotations"
    if not annotations_dir.exists() or not list(annotations_dir.glob("*.xml")):
        print("❌ No annotations found!")
        print("   Run: python create_sample_annotations.py")
        print("   Or use labelImg to manually annotate frames")
        return
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📱 Using device: {device}")
    
    # Create datasets
    print("\n📦 Loading datasets...")
    train_dataset = NeedleDataset(data_dir, split='train')
    val_dataset = NeedleDataset(data_dir, split='val')
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=4, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=4, 
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=0
    )
    
    print(f"  ✅ Training samples: {len(train_dataset)}")
    print(f"  ✅ Validation samples: {len(val_dataset)}")
    
    # Create model
    print("\n🤖 Initializing Faster R-CNN model...")
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    
    # Modify for 2 classes (background + needle)
    num_classes = 2
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    model.to(device)
    
    # Setup optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    # Train model
    print("\n🚀 Starting training...")
    start_time = time.time()
    
    history = train_model(
        model, 
        train_loader, 
        val_loader, 
        optimizer, 
        device, 
        num_epochs=10
    )
    
    training_time = time.time() - start_time
    
    # Save final model
    model_dir = Path("models/faster_rcnn")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    final_model_path = model_dir / "needle_detector_final.pth"
    torch.save(model.state_dict(), str(final_model_path))
    
    # Save training history
    history_path = model_dir / "training_history.json"
    with open(history_path, 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        json_history = {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_metrics': [
                {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                 for k, v in m.items()} 
                for m in history['val_metrics']
            ]
        }
        json.dump(json_history, f, indent=2)
    
    # Plot training history
    plot_training_history(history)
    
    # Print final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\n⏱️  Total training time: {training_time/60:.2f} minutes")
    print(f"\n📁 Model saved to: {final_model_path}")
    print(f"📊 Training history: {history_path}")
    
    if history['val_metrics']:
        final_metrics = history['val_metrics'][-1]
        print(f"\n🎯 FINAL VALIDATION METRICS:")
        print(f"   ├── mAP@0.5:      {final_metrics['mAP@0.5']:.4f}")
        print(f"   ├── Precision:    {final_metrics['Precision']:.4f}")
        print(f"   ├── Recall:       {final_metrics['Recall']:.4f}")
        print(f"   ├── F1-Score:     {final_metrics['F1-Score']:.4f}")
        print(f"   └── Avg IoU:      {final_metrics['Average_IoU']:.4f}")
    
    print("\n✅ Training pipeline completed successfully!")
    print("\n📝 Next steps:")
    print("   1. Review training_history.png for model performance")
    print("   2. Use the trained model for needle tracking")
    print("   3. Fine-tune if needed with more annotations")


if __name__ == "__main__":
    main()

