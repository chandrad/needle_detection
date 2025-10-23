#!/usr/bin/env python3
"""
Status check script for the foreign body detection project.
"""

from pathlib import Path
import glob

def check_status():
    """Check the current status of the project."""
    print("🔍 Foreign Body Detection Project Status")
    print("=" * 50)
    
    # Check video download
    video_files = list(Path("data/raw").glob("*.mp4"))
    if video_files:
        video_size = video_files[0].stat().st_size / (1024*1024)  # MB
        print(f"✅ Video Downloaded: {video_files[0].name} ({video_size:.1f} MB)")
    else:
        print("❌ No video file found in data/raw/")
    
    # Check frames extraction
    frame_files = list(Path("data/frames").glob("*.jpg"))
    if frame_files:
        print(f"✅ Frames Extracted: {len(frame_files)} frames")
        
        # Check time range coverage
        timestamps = []
        for frame in frame_files[:10]:  # Check first 10 frames
            name_parts = frame.stem.split('_')
            if len(name_parts) >= 4:
                timestamp = name_parts[-1].replace('-', ':')
                timestamps.append(timestamp)
        
        if timestamps:
            print(f"   📅 Time Range: {timestamps[0]} to {timestamps[-1]} (sample)")
    else:
        print("❌ No frames found in data/frames/")
    
    # Check dataset splits
    train_file = Path("data/train.txt")
    val_file = Path("data/val.txt")
    
    if train_file.exists() and val_file.exists():
        with open(train_file) as f:
            train_count = len(f.readlines())
        with open(val_file) as f:
            val_count = len(f.readlines())
        print(f"✅ Dataset Splits: {train_count} train, {val_count} validation")
    else:
        print("⚠️  Dataset splits not created")
    
    # Check annotations
    annotation_files = list(Path("data/annotations").glob("*.xml"))
    if annotation_files:
        print(f"✅ Annotations: {len(annotation_files)} files")
        annotation_coverage = (len(annotation_files) / len(frame_files)) * 100 if frame_files else 0
        print(f"   📊 Coverage: {annotation_coverage:.1f}%")
    else:
        print("⚠️  No annotations found - Need to annotate frames before training")
    
    # Check model directory
    model_dir = Path("models/faster_rcnn")
    if model_dir.exists():
        model_files = list(model_dir.glob("*.pth"))
        if model_files:
            print(f"✅ Trained Models: {len(model_files)} found")
        else:
            print("⏳ Model directory ready, no trained models yet")
    else:
        print("⏳ Model directory ready")
    
    print("\n🎯 Next Steps:")
    if not annotation_files:
        print("1. Install labelImg: pip install labelImg")
        print("2. Run: labelImg data/frames/")
        print("3. Annotate needle objects in frames")
        print("4. Save annotations to data/annotations/")
    else:
        print("1. Ready to train model: python train_frcnn.py")
    
    print("\n📋 Project Structure:")
    for path in sorted(Path(".").rglob("*")):
        if path.is_file() and not path.name.startswith('.'):
            relative_path = path.relative_to(Path("."))
            print(f"   {relative_path}")

if __name__ == "__main__":
    check_status()
