#!/usr/bin/env python3
"""
Prepare repository for GitHub by copying only essential files.
"""

import shutil
from pathlib import Path
import os

def prepare_repo():
    """Prepare repository with only essential files."""
    
    print("🚀 Preparing repository for GitHub...")
    
    # Create clean directory structure
    clean_dirs = [
        "data/annotations",
        "data/sample_frames", 
        "data/yolo_dataset/images/train",
        "data/yolo_dataset/images/val",
        "data/yolo_dataset/labels/train",
        "data/yolo_dataset/labels/val",
        "utils",
        "scripts"
    ]
    
    for dir_path in clean_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"  ✅ Created: {dir_path}")
    
    # Copy annotations
    print("\n📄 Copying annotations...")
    annotations_source = Path("data/annotations")
    if annotations_source.exists():
        for xml_file in annotations_source.glob("sample_*.xml"):
            shutil.copy2(xml_file, f"data/annotations/{xml_file.name}")
            print(f"  ✅ Copied: {xml_file.name}")
    
    # Copy sample frames (only a few for demonstration)
    print("\n🖼️  Copying sample frames...")
    sample_frames_source = Path("data/sample_frames")
    if sample_frames_source.exists():
        count = 0
        for img_file in sample_frames_source.glob("sample_*.jpg"):
            if count < 10:  # Only copy first 10 for demo
                shutil.copy2(img_file, f"data/sample_frames/{img_file.name}")
                print(f"  ✅ Copied: {img_file.name}")
                count += 1
    
    # Copy YOLO dataset config
    print("\n📊 Copying YOLO dataset config...")
    yolo_config_source = Path("data/yolo_dataset/dataset.yaml")
    if yolo_config_source.exists():
        shutil.copy2(yolo_config_source, "data/yolo_dataset/dataset.yaml")
        print(f"  ✅ Copied: dataset.yaml")
    
    # Copy YOLO labels (only a few for demo)
    print("\n🏷️  Copying YOLO labels...")
    yolo_labels_source = Path("data/yolo_dataset/labels")
    if yolo_labels_source.exists():
        count = 0
        for split in ["train", "val"]:
            split_dir = yolo_labels_source / split
            if split_dir.exists():
                for txt_file in split_dir.glob("*.txt"):
                    if count < 5:  # Only copy first 5 for demo
                        shutil.copy2(txt_file, f"data/yolo_dataset/labels/{split}/{txt_file.name}")
                        print(f"  ✅ Copied: {split}/{txt_file.name}")
                        count += 1
    
    # Copy utility scripts
    print("\n🔧 Copying utility scripts...")
    utils_files = [
        "utils/video_processing.py",
        "utils/dataset_loader.py"
    ]
    
    for util_file in utils_files:
        if Path(util_file).exists():
            shutil.copy2(util_file, util_file)
            print(f"  ✅ Copied: {util_file}")
    
    # Copy training scripts
    print("\n🤖 Copying training scripts...")
    script_files = [
        "train_frcnn.py",
        "train_yolov9n.py", 
        "quick_train.py",
        "performance_comparison.py",
        "demo_extract_frames.py",
        "create_sample_annotations.py",
        "simple_train.py",
        "simple_annotator.py"
    ]
    
    for script_file in script_files:
        if Path(script_file).exists():
            shutil.copy2(script_file, f"scripts/{script_file}")
            print(f"  ✅ Copied: {script_file}")
    
    # Copy configuration files
    print("\n⚙️  Copying configuration files...")
    config_files = [
        "requirements.txt",
        "README.md",
        "LICENSE",
        ".gitignore"
    ]
    
    for config_file in config_files:
        if Path(config_file).exists():
            print(f"  ✅ Ready: {config_file}")
    
    print(f"\n✅ Repository preparation complete!")
    print(f"📁 Essential files copied to clean structure")
    print(f"🚫 Large files excluded via .gitignore")

if __name__ == "__main__":
    prepare_repo()
