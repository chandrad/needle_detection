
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
        
        print("\n🎯 SIMPLE ANNOTATION TOOL")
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
        print(f"\n✅ Annotation session complete!")

if __name__ == "__main__":
    annotator = SimpleAnnotator("data/frames", "data/annotations")
    annotator.run()
