#!/usr/bin/env python3
"""
Demo script for extracting frames from the specific time range.
This script demonstrates how to use the video processing utilities.
"""

import sys
from pathlib import Path
from utils.video_processing import extract_frames_from_time_range, download_youtube_video

def main():
    """Demo the frame extraction workflow."""
    print("=== Foreign Body Detection - Frame Extraction Demo ===")
    
    # YouTube video URL
    video_url = "https://youtu.be/D2CgcuRK_D4?si=87Q9VCgfjcrRTw44"
    
    print(f"Target video: {video_url}")
    print("Time range: 32:50 to 41:52 (needle stitching action)")
    
    # Try to download the video
    print("\n1. Attempting to download video...")
    video_path = download_youtube_video(video_url)
    
    if not video_path:
        print("\n❌ Video download failed due to age restriction.")
        print("\nManual steps required:")
        print("1. Download the video manually from YouTube")
        print("2. Place it in the 'data/raw/' directory")
        print("3. Update the variable 'manual_video_path' below with the filename")
        
        # Check if there's already a video file in raw directory
        raw_dir = Path("data/raw")
        video_files = list(raw_dir.glob("*.mp4")) + list(raw_dir.glob("*.mkv")) + list(raw_dir.glob("*.webm"))
        
        if video_files:
            print(f"\n✅ Found existing video file: {video_files[0].name}")
            video_path = str(video_files[0])
        else:
            print("\nNo video file found in data/raw/")
            print("Please download the video manually and place it in data/raw/")
            return
    
    print(f"\n✅ Video available at: {video_path}")
    
    # Extract frames from the specific time range
    print("\n2. Extracting frames from 32:50 to 41:52...")
    
    try:
        extracted_frames = extract_frames_from_time_range(
            video_path=video_path,
            start_time="32:50",
            end_time="41:52",
            output_dir="data/frames",
            fps=2  # Extract 2 frames per second for reasonable dataset size
        )
        
        print(f"✅ Successfully extracted {len(extracted_frames)} frames")
        print(f"Frames saved to: data/frames/")
        
        # Show some statistics
        from utils.dataset_loader import ObjectDetectionDataset
        dataset = ObjectDetectionDataset()
        
        print(f"\n3. Dataset information:")
        print(f"   Total frames: {len(dataset.get_frame_files())}")
        
        # Create dataset splits
        print(f"\n4. Creating train/validation splits...")
        dataset.create_dataset_split(train_ratio=0.8, val_ratio=0.2)
        
        print(f"\n🎯 Next steps:")
        print(f"   1. Use labelImg or similar tool to annotate needles in data/frames/")
        print(f"   2. Save annotations to data/annotations/")
        print(f"   3. Run: python train_frcnn.py")
        
    except Exception as e:
        print(f"❌ Error extracting frames: {e}")
        print("Make sure the video file is valid and accessible.")


if __name__ == "__main__":
    main()
