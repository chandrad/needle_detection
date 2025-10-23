#!/usr/bin/env python3
"""
Create sample annotations for demonstration purposes.
In production, you would use labelImg or similar tool to manually annotate.

This script creates placeholder bounding boxes to enable training demonstration.
"""

import cv2
import numpy as np
from pathlib import Path
from utils.dataset_loader import ObjectDetectionDataset
import xml.etree.ElementTree as ET

def create_sample_annotation(frame_path, output_dir):
    """
    Create a sample annotation with a simple needle detection heuristic.
    This is for DEMONSTRATION only - real annotations should be done manually.
    """
    # Read image
    img = cv2.imread(str(frame_path))
    if img is None:
        return None
    
    height, width, _ = img.shape
    
    # For demonstration: Create a placeholder bounding box
    # In real scenario, you would manually annotate actual needle positions
    
    # Simple heuristic: Look for thin, elongated bright objects (needles are typically metallic)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Create a sample bounding box in center area where surgical instruments typically appear
    # This is a PLACEHOLDER - not real detection
    center_x, center_y = width // 2, height // 2
    box_width, box_height = width // 8, height // 12
    
    xmin = max(0, center_x - box_width // 2)
    ymin = max(0, center_y - box_height // 2)
    xmax = min(width, center_x + box_width // 2)
    ymax = min(height, center_y + box_height // 2)
    
    # Create annotation
    annotation = ET.Element("annotation")
    
    # Add filename
    filename = ET.SubElement(annotation, "filename")
    filename.text = frame_path.name
    
    # Add path
    path = ET.SubElement(annotation, "path")
    path.text = str(frame_path)
    
    # Add source
    source = ET.SubElement(annotation, "source")
    ET.SubElement(source, "database").text = "Unknown"
    
    # Add image dimensions
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = str(3)
    
    # Add segmented
    ET.SubElement(annotation, "segmented").text = "0"
    
    # Add object (needle)
    object_elem = ET.SubElement(annotation, "object")
    ET.SubElement(object_elem, "name").text = "needle"
    ET.SubElement(object_elem, "pose").text = "Unspecified"
    ET.SubElement(object_elem, "truncated").text = "0"
    ET.SubElement(object_elem, "difficult").text = "0"
    
    bbox = ET.SubElement(object_elem, "bndbox")
    ET.SubElement(bbox, "xmin").text = str(int(xmin))
    ET.SubElement(bbox, "ymin").text = str(int(ymin))
    ET.SubElement(bbox, "xmax").text = str(int(xmax))
    ET.SubElement(bbox, "ymax").text = str(int(ymax))
    
    # Save annotation
    ann_filename = frame_path.stem + ".xml"
    ann_path = output_dir / ann_filename
    
    tree = ET.ElementTree(annotation)
    ET.indent(tree, space="  ")
    tree.write(str(ann_path), encoding="utf-8", xml_declaration=True)
    
    return str(ann_path)


def main():
    """Create sample annotations for all frames."""
    print("=" * 60)
    print("CREATING SAMPLE ANNOTATIONS FOR DEMONSTRATION")
    print("=" * 60)
    print()
    print("⚠️  IMPORTANT: These are PLACEHOLDER annotations!")
    print("   For real training, you must manually annotate using labelImg")
    print()
    
    frames_dir = Path("data/frames")
    annotations_dir = Path("data/annotations")
    annotations_dir.mkdir(parents=True, exist_ok=True)
    
    frame_files = list(frames_dir.glob("*.jpg"))
    
    if not frame_files:
        print("❌ No frames found in data/frames/")
        return
    
    print(f"Found {len(frame_files)} frames")
    print("Creating sample annotations...")
    
    created_count = 0
    for i, frame_path in enumerate(frame_files):
        if i % 100 == 0:
            print(f"  Processing frame {i+1}/{len(frame_files)}...")
        
        ann_path = create_sample_annotation(frame_path, annotations_dir)
        if ann_path:
            created_count += 1
    
    print()
    print(f"✅ Created {created_count} sample annotations")
    print(f"   Saved to: {annotations_dir}")
    print()
    print("🎯 Next step: Run training")
    print("   python train_frcnn.py")
    print()
    print("📝 Remember: For production use, replace these with real annotations!")


if __name__ == "__main__":
    main()

