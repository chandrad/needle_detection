#!/usr/bin/env python3
"""
Visual guide showing what needles look like in surgical frames.
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def create_visual_guide():
    """Create a visual guide for needle annotation."""
    
    print("="*60)
    print(" VISUAL GUIDE: WHAT TO ANNOTATE AS NEEDLES")
    print("="*60)
    
    frames_dir = Path("data/frames")
    frame_files = list(frames_dir.glob("*.jpg"))
    
    if not frame_files:
        print("No frames found!")
        return
    
    # Take a few sample frames
    sample_frames = frame_files[::200][:3]  # Every 200th frame, first 3
    
    print(f"\n📸 Sample frames from your surgical video:")
    print(f"   These show typical needle appearances")
    
    fig, axes = plt.subplots(1, len(sample_frames), figsize=(15, 5))
    if len(sample_frames) == 1:
        axes = [axes]
    
    for i, frame_path in enumerate(sample_frames):
        img = cv2.imread(str(frame_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        axes[i].imshow(img_rgb)
        axes[i].set_title(f"Frame {i+1}\n{frame_path.name}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig("needle_annotation_guide.png", dpi=150, bbox_inches='tight')
    print(f"\n✅ Visual guide saved: needle_annotation_guide.png")
    
    print(f"\n🎯 WHAT TO LOOK FOR:")
    print(f"  • Thin, metallic objects (needles)")
    print(f"  • Sharp points and straight shafts")
    print(f"  • Reflective metallic surfaces")
    print(f"  • Objects being manipulated by surgical tools")
    
    print(f"\n❌ WHAT NOT TO ANNOTATE:")
    print(f"  • Scissors, forceps, clamps")
    print(f"  • Sutures/threads (unless attached to needle)")
    print(f"  • Surgical instruments")
    print(f"  • Tissue or organs")
    
    print(f"\n📏 ANNOTATION STYLE:")
    print(f"  • Draw tight boxes around needle tips and shafts")
    print(f"  • Include the entire visible needle")
    print(f"  • Don't include too much background")
    print(f"  • Be consistent across frames")

if __name__ == "__main__":
    create_visual_guide()
