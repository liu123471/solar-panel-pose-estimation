import os
import yaml
from ultralytics import YOLO
import torch

def train_corner_detection():
    """
    训练YOLOv8模型来检测光伏板的四个角点
    """
    
    # 检查CUDA是否可用
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载预训练模型
    model = YOLO('yolov8n-pose.pt')  # 使用姿态估计模型，适合关键点检测
    
    # 训练配置
    training_config = {
        'data': 'C:\\Users\\a1815\\Downloads\\c.v2i.yolov8\\data.yaml',
        'epochs': 100,
        'imgsz': 640,
        'batch': 16,
        'device': device,
        'workers': 4,
        'patience': 20,
        'save': True,
        'exist_ok': True,
        'project': 'solar_panel_corner_detection',
        'name': 'yolov8_corner_detection',
    }
    
    # 开始训练
    print("开始训练光伏板角点检测模型...")
    results = model.train(**training_config)
    
    print("训练完成！")
    return results

def validate_model():
    """
    验证训练好的模型
    """
    model_path = 'solar_panel_corner_detection/yolov8_corner_detection/weights/best.pt'
    
    if os.path.exists(model_path):
        model = YOLO(model_path)
        
        # 在验证集上验证
        results = model.val(data='data.yaml')
        print("验证结果:")
        print(f"mAP50: {results.box.map50:.3f}")
        print(f"mAP50-95: {results.box.map:.3f}")
        print(f"关键点精度: {results.pose.ap:.3f}")
        
        return results
    else:
        print("模型文件不存在，请先训练模型")
        return None

if __name__ == "__main__":
    # 训练模型
    train_results = train_corner_detection()
    
    # 验证模型
    validate_model()
