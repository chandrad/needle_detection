# train_frcnn.py
"""
Training script for Faster R-CNN on foreign body detection.
"""

import os
import sys
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from utils.dataset_loader import ObjectDetectionDataset
import xml.etree.ElementTree as ET
from PIL import Image
import torch.nn as nn


class NeedleDataset(torch.utils.data.Dataset):
    """Custom dataset class for needle detection."""
    
    def __init__(self, data_dir, split='train', transform=None):
        """
        Args:
            data_dir: Path to data directory
            split: 'train' or 'val'
            transform: Optional transform to be applied on images
        """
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
        
        # Class mapping
        self.class_to_id = {"needle": 1}
        self.id_to_class = {1: "needle"}
        
    def __len__(self):
        return len(self.file_ids)
    
    def __getitem__(self, idx):
        # Get file ID
        file_id = self.file_ids[idx]
        
        # Load image
        img_path = self.frames_dir / f"{file_id}.jpg"
        if not img_path.exists():
            img_path = self.frames_dir / f"{file_id}.png"
        
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        
        # Load annotations
        ann_path = self.annotations_dir / f"{file_id}.xml"
        
        if not ann_path.exists():
            # No annotation file - create empty targets
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes, labels = self._load_annotations(ann_path, image.size)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        target = {
            "boxes": boxes,
            "labels": labels
        }
        
        return image, target
    
    def _load_annotations(self, ann_path, image_size):
        """Load bounding box annotations from XML file."""
        tree = ET.parse(ann_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        img_width, img_height = image_size
        
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in self.class_to_id:
                continue  # Skip unknown classes
            
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            
            # Normalize coordinates if needed (optional)
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_id[class_name])
        
        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        
        return boxes, labels


def get_transform():
    """Get data augmentation transforms for training."""
    transforms_list = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ]
    return transforms.Compose(transforms_list)


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return tuple(zip(*batch))


def train_model(model, dataloader, optimizer, device, num_epochs=10):
    """Train the Faster R-CNN model."""
    model.train()
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        
        for batch_idx, (images, targets) in enumerate(dataloader):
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
            
            running_loss += losses.item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch [{epoch}/{num_epochs}], Batch [{batch_idx}/{len(dataloader)}], Loss: {losses.item():.4f}')
        
        avg_loss = running_loss / len(dataloader)
        print(f'Epoch [{epoch}/{num_epochs}], Average Loss: {avg_loss:.4f}')


def evaluate_model(model, dataloader, device):
    """Evaluate the trained model."""
    model.eval()
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Get predictions
            outputs = model(images)
            
            # Here you would implement your evaluation metric
            # For now, just counting samples
            total_samples += len(images)
    
    print(f"Evaluation completed on {total_samples} samples")


def create_tracking_script():
    """Create a script for tracking needle movement."""
    tracking_script = """
# needle_tracking.py
import cv2
import numpy as np
import torch
from train_frcnn import get_transform
from utils.dataset_loader import ObjectDetectionDataset

class NeedleTracker:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = torch.load(model_path, map_location=device)
        self.model.eval()
        self.transform = get_transform()
        
        # Tracking variables
        self.needle_positions = []
        self.frame_timestamps = []
    
    def detect_and_track(self, frame, timestamp=None):
        # Preprocess frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame_rgb)
        frame_tensor = self.transform(frame_pil).unsqueeze(0).to(self.device)
        
        # Detect objects
        with torch.no_grad():
            predictions = self.model(frame_tensor)
        
        # Extract needle detections
        needle_boxes = []
        for pred in predictions:
            boxes = pred['boxes'].cpu().numpy()
            labels = pred['labels'].cpu().numpy()
            scores = pred['scores'].cpu().numpy()
            
            for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
                if label == 1 and score > 0.5:  # needle class with confidence > 0.5
                    needle_boxes.append(box)
        
        # Track needle positions
        if needle_boxes:
            # Use center of first detected needle
            x1, y1, x2, y2 = needle_boxes[0]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            self.needle_positions.append((center_x, center_y))
            if timestamp:
                self.frame_timestamps.append(timestamp)
        
        return needle_boxes
    
    def get_movement_analysis(self):
        if len(self.needle_positions) < 2:
            return None
        
        positions = np.array(self.needle_positions)
        
        return {
            'entry_time': self.frame_timestamps[0] if self.frame_timestamps else None,
            'exit_time': self.frame_timestamps[-1] if self.frame_timestamps else None,
            'total_frames': len(self.needle_positions),
            'movement_distance': np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)),
            'start_position': positions[0].tolist(),
            'end_position': positions[-1].tolist()
        }
"""
    
    with open("needle_tracking.py", "w") as f:
        f.write(tracking_script)
    
    print("Created needle_tracking.py for object tracking")


def main():
    """Main training function."""
    print("Starting Faster R-CNN training for needle detection...")
    
    # Check if data exists
    data_dir = Path("data")
    if not (data_dir / "frames").exists():
        print("No frames found. Please run video processing first:")
        print("python utils/video_processing.py")
        return
    
    # Check if annotations exist
    dataset_handler = ObjectDetectionDataset()
    if not dataset_handler.validate_annotations():
        print("Missing annotations. Please annotate the frames first:")
        print("1. Use a tool like labelImg to annotate frames in data/frames/")
        print("2. Save annotations to data/annotations/")
        return
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = NeedleDataset(data_dir, split='train', transform=get_transform())
    val_dataset = NeedleDataset(data_dir, split='val', transform=get_transform())
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, 
                             collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, 
                           collate_fn=collate_fn)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create model
    num_classes = 2  # background + needle
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    model.roi_heads.box_predictor.cls_score = nn.Linear(model.roi_heads.box_predictor.cls_score.in_features, num_classes)
    model.roi_heads.box_predictor.bbox_pred = nn.Linear(model.roi_heads.box_predictor.bbox_pred.in_features, num_classes * 4)
    
    model.to(device)
    
    # Setup optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    # Train model
    print("Starting training...")
    train_model(model, train_loader, optimizer, device, num_epochs=10)
    
    # Save model
    model_path = "models/faster_rcnn/needle_detector.pth"
    Path("models/faster_rcnn").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")
    
    # Evaluate model
    print("Evaluating model...")
    evaluate_model(model, val_loader, device)
    
    # Create tracking script
    create_tracking_script()
    
    print("Training completed!")
    print("\nNext steps:")
    print("1. Use the trained model with needle_tracking.py for object tracking")
    print("2. Analyze needle entry/exit times and movement patterns")


if __name__ == "__main__":
    main()
