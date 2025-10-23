#!/usr/bin/env python3
"""
Guide for manual annotation using online tools and local methods.
"""

import os
import webbrowser
from pathlib import Path

def setup_annotation_guide():
    """Setup guide for manual annotation."""
    
    print("="*70)
    print(" MANUAL ANNOTATION GUIDE FOR NEEDLE DETECTION")
    print("="*70)
    
    frames_dir = Path("data/frames")
    annotations_dir = Path("data/annotations")
    
    # Count frames
    frame_files = list(frames_dir.glob("*.jpg"))
    print(f"\n📊 Dataset Overview:")
    print(f"  • Total frames: {len(frame_files)}")
    print(f"  • Time range: 32:50 to 41:52 (9 minutes)")
    print(f"  • Current annotations: {len(list(annotations_dir.glob('*.xml')))}")
    
    print(f"\n🎯 ANNOTATION STRATEGY:")
    print(f"  1. Start with every 10th frame (reduce workload)")
    print(f"  2. Focus on frames where needles are clearly visible")
    print(f"  3. Annotate 100-200 frames for good training data")
    print(f"  4. Use consistent bounding box style")
    
    print(f"\n📝 ANNOTATION GUIDELINES:")
    print(f"  • Draw tight boxes around needle tips and shafts")
    print(f"  • Include partial needles if they're partially visible")
    print(f"  • Label as 'needle' class")
    print(f"  • Avoid annotating surgical instruments (scissors, forceps)")
    print(f"  • Focus on metallic needle objects")
    
    return frame_files

def method_1_online_tool():
    """Method 1: Online annotation tool."""
    print(f"\n🌐 METHOD 1: ONLINE ANNOTATION TOOL")
    print(f"="*50)
    
    print(f"1. Visit: https://www.makesense.ai/")
    print(f"2. Click 'Get Started'")
    print(f"3. Upload frames from: data/frames/")
    print(f"4. Create label: 'needle'")
    print(f"5. Draw bounding boxes around needles")
    print(f"6. Export as 'Pascal VOC XML'")
    print(f"7. Save to: data/annotations/")
    
    # Open browser
    try:
        webbrowser.open("https://www.makesense.ai/")
        print(f"\n✅ Browser opened to makesense.ai")
    except:
        print(f"\n⚠️  Please manually visit: https://www.makesense.ai/")

def method_2_local_tool():
    """Method 2: Local annotation tool."""
    print(f"\n💻 METHOD 2: LOCAL ANNOTATION TOOL")
    print(f"="*50)
    
    print(f"Try installing labelImg with conda:")
    print(f"  conda install -c conda-forge labelimg")
    print(f"")
    print(f"Then run:")
    print(f"  labelImg data/frames/")
    print(f"")
    print(f"Settings:")
    print(f"  • Change save format to 'Pascal VOC'")
    print(f"  • Set default class to 'needle'")
    print(f"  • Use 'W' key to create new box")
    print(f"  • Use 'D' key to go to next image")

def method_3_python_tool():
    """Method 3: Simple Python annotation tool."""
    print(f"\n🐍 METHOD 3: SIMPLE PYTHON ANNOTATION TOOL")
    print(f"="*50)
    
    print(f"Creating a simple annotation tool...")
    
    annotation_script = '''
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path
import os

class SimpleAnnotator:
    def __init__(self, frames_dir, annotations_dir):
        self.frames_dir = Path(frames_dir)
        self.annotations_dir = Path(annotations_dir)
        self.annotations_dir.mkdir(exist_ok=True)
        
        self.frame_files = sorted(list(self.frames_dir.glob("*.jpg")))
        self.current_idx = 0
        self.boxes = []
        self.drawing = False
        self.start_point = None
        self.end_point = None
        
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            if self.start_point and self.end_point:
                # Ensure proper box coordinates
                x1 = min(self.start_point[0], self.end_point[0])
                y1 = min(self.start_point[1], self.end_point[1])
                x2 = max(self.start_point[0], self.end_point[0])
                y2 = max(self.start_point[1], self.end_point[1])
                
                if x2 - x1 > 10 and y2 - y1 > 10:  # Minimum box size
                    self.boxes.append((x1, y1, x2, y2))
                    print(f"Added box: ({x1}, {y1}, {x2}, {y2})")
    
    def save_annotation(self, frame_path):
        """Save current boxes as XML annotation."""
        if not self.boxes:
            return
            
        img = cv2.imread(str(frame_path))
        height, width = img.shape[:2]
        
        # Create XML annotation
        annotation = ET.Element("annotation")
        
        # Add filename
        filename = ET.SubElement(annotation, "filename")
        filename.text = frame_path.name
        
        # Add image dimensions
        size = ET.SubElement(annotation, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = "3"
        
        # Add objects
        for box in self.boxes:
            obj = ET.SubElement(annotation, "object")
            ET.SubElement(obj, "name").text = "needle"
            ET.SubElement(obj, "difficult").text = "0"
            
            bbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bbox, "xmin").text = str(box[0])
            ET.SubElement(bbox, "ymin").text = str(box[1])
            ET.SubElement(bbox, "xmax").text = str(box[2])
            ET.SubElement(bbox, "ymax").text = str(box[3])
        
        # Save XML
        ann_path = self.annotations_dir / f"{frame_path.stem}.xml"
        tree = ET.ElementTree(annotation)
        ET.indent(tree, space="  ")
        tree.write(str(ann_path), encoding="utf-8", xml_declaration=True)
        print(f"Saved annotation: {ann_path}")
    
    def run(self):
        """Run the annotation tool."""
        cv2.namedWindow("Needle Annotation Tool", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Needle Annotation Tool", self.mouse_callback)
        
        print("\\n🎯 SIMPLE ANNOTATION TOOL")
        print("="*40)
        print("Controls:")
        print("  • Left click + drag: Draw bounding box")
        print("  • 'n': Next image")
        print("  • 'p': Previous image")
        print("  • 's': Save current annotations")
        print("  • 'c': Clear current boxes")
        print("  • 'q': Quit")
        print("="*40)
        
        while self.current_idx < len(self.frame_files):
            frame_path = self.frame_files[self.current_idx]
            img = cv2.imread(str(frame_path))
            
            # Draw existing boxes
            display_img = img.copy()
            for i, box in enumerate(self.boxes):
                cv2.rectangle(display_img, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(display_img, f"Needle {i+1}", (box[0], box[1]-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame info
            cv2.putText(display_img, f"Frame {self.current_idx+1}/{len(self.frame_files)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(display_img, f"Boxes: {len(self.boxes)}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.imshow("Needle Annotation Tool", display_img)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('n'):
                self.save_annotation(frame_path)
                self.boxes = []
                self.current_idx += 1
            elif key == ord('p') and self.current_idx > 0:
                self.save_annotation(frame_path)
                self.boxes = []
                self.current_idx -= 1
            elif key == ord('s'):
                self.save_annotation(frame_path)
            elif key == ord('c'):
                self.boxes = []
                print("Cleared boxes")
        
        cv2.destroyAllWindows()
        print(f"\\n✅ Annotation session complete!")

if __name__ == "__main__":
    annotator = SimpleAnnotator("data/frames", "data/annotations")
    annotator.run()
'''
    
    with open("simple_annotator.py", "w") as f:
        f.write(annotation_script)
    
    print(f"✅ Created: simple_annotator.py")
    print(f"")
    print(f"To use:")
    print(f"  python simple_annotator.py")
    print(f"")
    print(f"This creates a simple GUI where you can:")
    print(f"  • Click and drag to draw boxes around needles")
    print(f"  • Navigate through frames")
    print(f"  • Save annotations automatically")

def create_sample_frames():
    """Create a sample set of frames for annotation."""
    print(f"\n📁 CREATING SAMPLE FRAMES FOR ANNOTATION")
    print(f"="*50)
    
    frames_dir = Path("data/frames")
    sample_dir = Path("data/sample_frames")
    sample_dir.mkdir(exist_ok=True)
    
    frame_files = sorted(list(frames_dir.glob("*.jpg")))
    
    # Select every 20th frame for annotation
    sample_frames = frame_files[::20][:50]  # First 50 samples
    
    print(f"Creating sample frames...")
    for i, frame_path in enumerate(sample_frames):
        sample_path = sample_dir / f"sample_{i:03d}.jpg"
        import shutil
        shutil.copy2(frame_path, sample_path)
    
    print(f"✅ Created {len(sample_frames)} sample frames in: data/sample_frames/")
    print(f"   These are easier to annotate than all 1,161 frames!")

def main():
    """Main annotation guide."""
    frame_files = setup_annotation_guide()
    
    print(f"\n🚀 CHOOSE YOUR ANNOTATION METHOD:")
    print(f"1. Online tool (easiest)")
    print(f"2. Local labelImg")
    print(f"3. Simple Python tool")
    print(f"4. Create sample frames")
    
    method_1_online_tool()
    method_2_local_tool()
    method_3_python_tool()
    create_sample_frames()
    
    print(f"\n📋 ANNOTATION CHECKLIST:")
    print(f"  □ Choose annotation method")
    print(f"  □ Annotate 100-200 frames with needles")
    print(f"  □ Save annotations as Pascal VOC XML")
    print(f"  □ Place XML files in data/annotations/")
    print(f"  □ Run training again: python simple_train.py")
    print(f"  □ Check improved metrics!")
    
    print(f"\n💡 TIPS FOR BETTER ANNOTATIONS:")
    print(f"  • Focus on frames where needles are clearly visible")
    print(f"  • Draw tight boxes around needle tips and shafts")
    print(f"  • Be consistent with box placement")
    print(f"  • Include partial needles if visible")
    print(f"  • Avoid annotating other surgical instruments")

if __name__ == "__main__":
    main()
