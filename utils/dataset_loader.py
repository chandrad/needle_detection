# dataset_loader.py
"""
Dataset loading utilities for foreign body detection project.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import xml.etree.ElementTree as ET


class ObjectDetectionDataset:
    """Class for handling object detection dataset operations."""
    
    def __init__(self, data_dir: str = "data", frames_dir: str = "frames"):
        """
        Initialize dataset handler.
        
        Args:
            data_dir: Root data directory
            frames_dir: Directory containing extracted frames
        """
        self.data_dir = Path(data_dir)
        self.frames_dir = self.data_dir / frames_dir
        self.annotations_dir = self.data_dir / "annotations"
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        
    def get_frame_files(self) -> List[Path]:
        """Get list of all frame files."""
        if not self.frames_dir.exists():
            return []
        return list(self.frames_dir.glob("*.jpg")) + list(self.frames_dir.glob("*.png"))
    
    def create_annotation_file(self, frame_path: Path, objects: List[Dict]) -> str:
        """
        Create annotation file for a frame in PASCAL VOC format.
        
        Args:
            frame_path: Path to the frame image
            objects: List of objects with bounding box coordinates
                   Format: [{"class": "needle", "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2}, ...]
        
        Returns:
            Path to created annotation file
        """
        # Load image to get dimensions
        img = cv2.imread(str(frame_path))
        if img is None:
            raise ValueError(f"Could not load image: {frame_path}")
        
        height, width, depth = img.shape
        
        # Create XML annotation
        annotation = ET.Element("annotation")
        
        # Add filename
        filename = ET.SubElement(annotation, "filename")
        filename.text = frame_path.name
        
        # Add image dimensions
        size = ET.SubElement(annotation, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = str(depth)
        
        # Add objects
        for obj in objects:
            object_elem = ET.SubElement(annotation, "object")
            ET.SubElement(object_elem, "name").text = obj["class"]
            ET.SubElement(object_elem, "difficult").text = "0"
            
            bbox = ET.SubElement(object_elem, "bndbox")
            ET.SubElement(bbox, "xmin").text = str(int(obj["xmin"]))
            ET.SubElement(bbox, "ymin").text = str(int(obj["ymin"]))
            ET.SubElement(bbox, "xmax").text = str(int(obj["xmax"]))
            ET.SubElement(bbox, "ymax").text = str(int(obj["ymax"]))
        
        # Save annotation file
        ann_filename = frame_path.stem + ".xml"
        ann_path = self.annotations_dir / ann_filename
        
        tree = ET.ElementTree(annotation)
        tree.write(str(ann_path), encoding="utf-8", xml_declaration=True)
        
        return str(ann_path)
    
    def create_dataset_split(self, train_ratio: float = 0.8, val_ratio: float = 0.2):
        """
        Create train/validation split for the dataset.
        
        Args:
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation
        """
        frame_files = self.get_frame_files()
        
        if not frame_files:
            print("No frame files found. Please extract frames first.")
            return
        
        # Shuffle and split
        np.random.shuffle(frame_files)
        
        n_total = len(frame_files)
        n_train = int(n_total * train_ratio)
        
        train_files = frame_files[:n_train]
        val_files = frame_files[n_train:]
        
        # Create split files
        self._create_split_file("train.txt", train_files)
        self._create_split_file("val.txt", val_files)
        
        print(f"Created dataset split:")
        print(f"  Training: {len(train_files)} files")
        print(f"  Validation: {len(val_files)} files")
    
    def _create_split_file(self, filename: str, file_list: List[Path]):
        """Create a file listing dataset split."""
        split_file = self.data_dir / filename
        with open(split_file, 'w') as f:
            for file_path in file_list:
                # Write relative path without extension (PASCAL VOC format)
                rel_path = file_path.relative_to(self.data_dir)
                f.write(f"{rel_path.stem}\n")
    
    def get_image_info(self, frame_path: Path) -> Dict:
        """Get image information (dimensions, etc.)."""
        img = cv2.imread(str(frame_path))
        if img is None:
            return {}
        
        height, width, channels = img.shape
        return {
            "width": width,
            "height": height,
            "channels": channels
        }
    
    def validate_annotations(self) -> bool:
        """Validate that all frames have corresponding annotation files."""
        frame_files = self.get_frame_files()
        missing_annotations = []
        
        for frame_path in frame_files:
            ann_path = self.annotations_dir / f"{frame_path.stem}.xml"
            if not ann_path.exists():
                missing_annotations.append(frame_path.name)
        
        if missing_annotations:
            print(f"Missing annotations for {len(missing_annotations)} frames:")
            for frame in missing_annotations[:10]:  # Show first 10
                print(f"  - {frame}")
            if len(missing_annotations) > 10:
                print(f"  ... and {len(missing_annotations) - 10} more")
            return False
        
        print("All frames have corresponding annotation files.")
        return True


def demo_annotation_creation():
    """Demo function to show how to create annotations."""
    dataset = ObjectDetectionDataset()
    
    frame_files = dataset.get_frame_files()
    if not frame_files:
        print("No frame files found. Run video processing first.")
        return
    
    # Example: Create a demo annotation for the first frame
    # In practice, you would use a labeling tool or manual annotation
    frame_path = frame_files[0]
    
    # Example needle object (you would need to get actual coordinates from annotation tool)
    objects = [
        {
            "class": "needle",
            "xmin": 100,
            "ymin": 150,
            "xmax": 200,
            "ymax": 250
        }
    ]
    
    try:
        ann_path = dataset.create_annotation_file(frame_path, objects)
        print(f"Created annotation file: {ann_path}")
    except Exception as e:
        print(f"Error creating annotation: {e}")


if __name__ == "__main__":
    # Initialize dataset handler
    dataset = ObjectDetectionDataset()
    
    # Check if frames exist
    frames = dataset.get_frame_files()
    print(f"Found {len(frames)} frame files")
    
    if frames:
        # Create dataset split
        dataset.create_dataset_split()
        
        # Validate annotations (will show missing ones)
        dataset.validate_annotations()
        
        print("\nNext steps:")
        print("1. Use a labeling tool (like labelImg) to annotate the frames")
        print("2. Run dataset.validate_annotations() again to check all annotations exist")
        print("3. Proceed with training the object detection model")
    else:
        print("No frames found. Please run video processing first.")
