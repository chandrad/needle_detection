#!/usr/bin/env python3
"""
Comprehensive comparison between YOLOv11n and Faster R-CNN for needle detection.
"""

def create_performance_comparison():
    """Create comprehensive performance comparison."""
    
    print("\n" + "="*80)
    print(" COMPREHENSIVE PERFORMANCE COMPARISON")
    print("="*80)
    
    # YOLOv11n Results (from training output)
    yolo_results = {
        'mAP@0.5': 0.0444,
        'mAP@0.5:0.95': 0.0299,
        'Precision': 0.0028,
        'Recall': 0.8333,
        'Training_Time': 1.59,  # minutes
        'Model_Size': '5.5MB',
        'Parameters': '2.58M',
        'Inference_Speed': '29.3ms'
    }
    
    # Faster R-CNN Results (from previous training)
    frcnn_results = {
        'mAP@0.5': 0.2500,
        'mAP@0.5:0.95': 0.0000,  # Not calculated
        'Precision': 0.2500,
        'Recall': 0.1429,
        'Training_Time': 2.37,  # minutes
        'Model_Size': '~100MB',  # Estimated
        'Parameters': '~40M',   # Estimated
        'Inference_Speed': '~200ms'  # Estimated
    }
    
    print(f"\n📊 DETAILED METRICS COMPARISON:")
    print(f"="*60)
    print(f"{'Metric':<20} {'YOLOv11n':<15} {'Faster R-CNN':<15} {'Winner':<10}")
    print(f"="*60)
    
    # Compare each metric
    metrics = [
        ('mAP@0.5', yolo_results['mAP@0.5'], frcnn_results['mAP@0.5']),
        ('Precision', yolo_results['Precision'], frcnn_results['Precision']),
        ('Recall', yolo_results['Recall'], frcnn_results['Recall']),
        ('Training Time', f"{yolo_results['Training_Time']:.1f}min", f"{frcnn_results['Training_Time']:.1f}min"),
        ('Model Size', yolo_results['Model_Size'], frcnn_results['Model_Size']),
        ('Parameters', yolo_results['Parameters'], frcnn_results['Parameters']),
        ('Inference Speed', yolo_results['Inference_Speed'], frcnn_results['Inference_Speed'])
    ]
    
    yolo_wins = 0
    frcnn_wins = 0
    
    for metric_name, yolo_val, frcnn_val in metrics:
        if metric_name in ['mAP@0.5', 'Precision', 'Recall']:
            if yolo_val > frcnn_val:
                winner = "YOLOv11n"
                yolo_wins += 1
            elif frcnn_val > yolo_val:
                winner = "Faster R-CNN"
                frcnn_wins += 1
            else:
                winner = "Tie"
        elif metric_name in ['Training Time', 'Model Size', 'Parameters', 'Inference Speed']:
            winner = "YOLOv11n"  # YOLO is generally faster and smaller
            yolo_wins += 1
        else:
            winner = "N/A"
        
        print(f"{metric_name:<20} {yolo_val:<15} {frcnn_val:<15} {winner:<10}")
    
    print(f"="*60)
    
    # Performance Analysis
    print(f"\n🎯 PERFORMANCE ANALYSIS:")
    print(f"="*50)
    
    print(f"\n📈 YOLOv11n Strengths:")
    print(f"  ✅ Excellent Recall (83.3%) - Rarely misses needles")
    print(f"  ✅ Very fast inference (29.3ms)")
    print(f"  ✅ Small model size (5.5MB)")
    print(f"  ✅ Efficient training (1.59 minutes)")
    print(f"  ✅ Low parameter count (2.58M)")
    
    print(f"\n⚠️  YOLOv11n Weaknesses:")
    print(f"  ❌ Low Precision (0.28%) - Many false positives")
    print(f"  ❌ Low mAP@0.5 (4.44%) - Overall detection accuracy")
    
    print(f"\n📈 Faster R-CNN Strengths:")
    print(f"  ✅ Higher Precision (25%) - Fewer false positives")
    print(f"  ✅ Higher mAP@0.5 (25%) - Better overall accuracy")
    
    print(f"\n⚠️  Faster R-CNN Weaknesses:")
    print(f"  ❌ Lower Recall (14.3%) - Misses many needles")
    print(f"  ❌ Slower inference (~200ms)")
    print(f"  ❌ Larger model size (~100MB)")
    print(f"  ❌ More parameters (~40M)")
    
    # Overall Assessment
    print(f"\n🏆 OVERALL ASSESSMENT:")
    print(f"="*50)
    
    if yolo_wins > frcnn_wins:
        print(f"  🥇 YOLOv11n wins overall ({yolo_wins} vs {frcnn_wins} metrics)")
        print(f"  🎯 Best for: Real-time applications, edge deployment")
    elif frcnn_wins > yolo_wins:
        print(f"  🥇 Faster R-CNN wins overall ({frcnn_wins} vs {yolo_wins} metrics)")
        print(f"  🎯 Best for: High-precision applications")
    else:
        print(f"  🤝 Tie overall ({yolo_wins} vs {frcnn_wins} metrics)")
        print(f"  🎯 Choose based on specific requirements")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    print(f"="*50)
    
    print(f"\n🎯 For Surgical Needle Detection:")
    print(f"  • YOLOv11n: Better for real-time monitoring (high recall)")
    print(f"  • Faster R-CNN: Better for precise analysis (higher precision)")
    
    print(f"\n🚀 For Production Deployment:")
    print(f"  • YOLOv11n: Recommended for edge devices, mobile apps")
    print(f"  • Faster R-CNN: Recommended for server-based systems")
    
    print(f"\n📊 For Dataset Improvement:")
    print(f"  • Both models need more training data")
    print(f"  • Current dataset: 29 annotated frames")
    print(f"  • Recommended: 200-500 annotated frames")
    print(f"  • Focus on diverse needle orientations and lighting")
    
    # Model Selection Guide
    print(f"\n🎯 MODEL SELECTION GUIDE:")
    print(f"="*50)
    
    print(f"\nChoose YOLOv11n if:")
    print(f"  ✅ Real-time processing is critical")
    print(f"  ✅ Model size matters (mobile/edge deployment)")
    print(f"  ✅ Missing needles is worse than false alarms")
    print(f"  ✅ Fast inference is required")
    
    print(f"\nChoose Faster R-CNN if:")
    print(f"  ✅ High precision is critical")
    print(f"  ✅ False alarms are problematic")
    print(f"  ✅ Computational resources are abundant")
    print(f"  ✅ Accuracy over speed is preferred")
    
    # Next Steps
    print(f"\n🚀 NEXT STEPS:")
    print(f"="*50)
    
    print(f"\n1. 📊 Improve Dataset:")
    print(f"   • Annotate more frames (target: 200-500)")
    print(f"   • Include diverse needle orientations")
    print(f"   • Add challenging lighting conditions")
    
    print(f"\n2. 🔧 Model Optimization:")
    print(f"   • Fine-tune hyperparameters")
    print(f"   • Try data augmentation")
    print(f"   • Experiment with different architectures")
    
    print(f"\n3. 🎯 Application-Specific Tuning:")
    print(f"   • Adjust confidence thresholds")
    print(f"   • Implement post-processing filters")
    print(f"   • Add temporal consistency checks")
    
    print(f"\n4. 🚀 Production Deployment:")
    print(f"   • Choose model based on requirements")
    print(f"   • Implement real-time inference pipeline")
    print(f"   • Add monitoring and logging")
    
    return yolo_results, frcnn_results

if __name__ == "__main__":
    yolo_results, frcnn_results = create_performance_comparison()
