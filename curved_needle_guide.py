#!/usr/bin/env python3
"""
Detailed guide for annotating curved needles with rectangles.
"""

def create_curved_needle_guide():
    """Create guide for curved needle annotation."""
    
    print("="*70)
    print(" CURVED NEEDLE ANNOTATION GUIDE")
    print("="*70)
    
    print("\n🎯 RECTANGLE ANNOTATION FOR CURVED NEEDLES:")
    print("="*50)
    
    print("\n📏 ANNOTATION STRATEGY:")
    print("1. **Encompass the entire needle** - both curved shaft and tip")
    print("2. **Draw tight rectangles** - minimize background inclusion")
    print("3. **Follow the needle's orientation** - rectangle should align with needle direction")
    print("4. **Include partial needles** - if only part is visible, annotate what you see")
    
    print("\n🔍 WHAT TO INCLUDE IN RECTANGLE:")
    print("✅ DO include:")
    print("  • Needle tip (sharp point)")
    print("  • Curved shaft")
    print("  • Any visible needle body")
    print("  • Suture thread attached to needle (if visible)")
    
    print("\n❌ DON'T include:")
    print("  • Surgical instruments (forceps, scissors)")
    print("  • Tissue or organs")
    print("  • Excessive background")
    print("  • Other needles (annotate separately)")
    
    print("\n📐 RECTANGLE PLACEMENT TECHNIQUES:")
    print("1. **Orient rectangle** along the needle's main axis")
    print("2. **Start at tip** and extend to include the shaft")
    print("3. **Make rectangle wide enough** to capture the curved portion")
    print("4. **Keep aspect ratio reasonable** - not too thin or too wide")
    
    print("\n🎨 VISUAL EXAMPLES:")
    print("┌─────────────────┐")
    print("│     ┌─────┐     │  ← Good: Tight rectangle around curved needle")
    print("│    ╱       ╲    │")
    print("│   ╱         ╲   │")
    print("│  ╱           ╲  │")
    print("│ ╱             ╲ │")
    print("└─────────────────┘")
    
    print("\n┌─────────────────────────────────┐")
    print("│  ┌─────┐                         │  ← Bad: Too much background")
    print("│ ╱       ╲                        │")
    print("│╱         ╲                       │")
    print("│           ╲                      │")
    print("└─────────────────────────────────┘")
    
    print("\n⚡ SPEED TIPS:")
    print("• **Use keyboard shortcuts** in makesense.ai")
    print("• **Copy annotations** between similar frames")
    print("• **Focus on clear frames** - skip blurry ones")
    print("• **Batch process** - annotate multiple frames at once")
    
    print("\n🎯 MAKESENSE.AI SETTINGS:")
    print("1. **Label name**: 'needle'")
    print("2. **Annotation type**: Rectangle")
    print("3. **Auto-save**: Enable")
    print("4. **Keyboard shortcuts**: Learn them!")
    
    print("\n⌨️ KEYBOARD SHORTCUTS:")
    print("• **Space**: Next image")
    print("• **Backspace**: Previous image")
    print("• **Ctrl+S**: Save annotation")
    print("• **Ctrl+Z**: Undo last box")
    print("• **Delete**: Remove selected box")
    
    print("\n📊 QUALITY CHECKLIST:")
    print("□ Rectangle includes entire visible needle")
    print("□ Minimal background included")
    print("□ Rectangle orientation follows needle")
    print("□ Consistent annotation style")
    print("□ All visible needles annotated")
    
    print("\n🚀 WORKFLOW:")
    print("1. **Open makesense.ai**")
    print("2. **Upload sample frames** from data/sample_frames/")
    print("3. **Create 'needle' label**")
    print("4. **Start annotating** with rectangles")
    print("5. **Export as Pascal VOC XML**")
    print("6. **Save to data/annotations/**")
    print("7. **Retrain model** and see improved metrics!")

if __name__ == "__main__":
    create_curved_needle_guide()
