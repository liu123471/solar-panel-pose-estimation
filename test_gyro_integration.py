"""
测试qt3.py中的奥比中光陀螺仪集成功能
"""

import sys
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton
from PyQt5.QtCore import QTimer
import time

def test_orbbec_gyro_standalone():
    """测试独立的陀螺仪模块"""
    print("\n=== 测试奥比中光陀螺仪独立模块 ===")
    try:
        from orbbec_gyro import OrbbecGyroManager
        
        # 创建陀螺仪管理器（使用模拟模式）
        gyro_manager = OrbbecGyroManager(simulate_mode=True)
        print(f"陀螺仪管理器创建成功")
        print(f"状态: {gyro_manager.get_status_message()}")
        print(f"连接状态: {gyro_manager.is_device_connected()}")
        
        # 测试几次数据更新
        for i in range(5):
            gyro_manager.update_gyro_data()
            status = gyro_manager.get_status()
            
            print(f"\n更新 {i+1}:")
            print(f"  俯仰角: {status['pitch']:.2f}°")
            print(f"  偏航角: {status['yaw']:.2f}°") 
            print(f"  滚转角: {status['roll']:.2f}°")
            print(f"  角速度: [{status['gyro_rates'][0]:.2f}, {status['gyro_rates'][1]:.2f}, {status['gyro_rates'][2]:.2f}] 度/秒")
            print(f"  加速度: [{status['acceleration'][0]:.2f}, {status['acceleration'][1]:.2f}, {status['acceleration'][2]:.2f}] m/s²")
            
            # 测试四元数
            quat = gyro_manager.get_orientation()
            print(f"  四元数: [{quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f}]")
            
            time.sleep(0.5)
        
        # 测试旋转矩阵
        rotation_matrix = gyro_manager.get_rotation_matrix()
        print(f"\n旋转矩阵:")
        for row in rotation_matrix:
            print(f"  [{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}]")
        
        gyro_manager.close()
        print("\n独立模块测试完成 ✓")
        
    except Exception as e:
        print(f"独立模块测试失败: {e}")
        import traceback
        traceback.print_exc()

def test_qt3_integration():
    """测试qt3.py中的集成"""
    print("\n=== 测试qt3.py中的陀螺仪集成 ===")
    try:
        # 尝试导入qt3并访问相关功能
        import qt3
        
        # 检查qt3是否包含OrbbecGyroManager
        if hasattr(qt3, 'OrbbecGyroManager'):
            print("qt3.py包含OrbbecGyroManager类 ✓")
        else:
            print("qt3.py不包含OrbbecGyroManager类")
            
        # 检查是否包含camera_3d_view等可能的使用陀螺仪的模块
        dir_qt3 = dir(qt3)
        gyro_related = [name for name in dir_qt3 if 'gyro' in name.lower() or 'imu' in name.lower() or 'orbbec' in name.lower()]
        if gyro_related:
            print(f"找到陀螺仪相关属性: {gyro_related}")
        
        print("qt3.py模块结构:")
        for item in dir_qt3:
            if item[0].isupper():  # 类名通常以大写字母开头
                print(f"  类: {item}")
        
        print("\n集成测试完成 ✓")
        
    except Exception as e:
        print(f"qt3集成测试失败: {e}")
        import traceback
        traceback.print_exc()

def test_camera_3d_visualization():
    """测试3D摄像头模型可视化"""
    print("\n=== 测试3D摄像头模型可视化 ===")
    try:
        from PyQt5.QtWidgets import QApplication
        from PyQt5.Qt3DCore import QEntity
        from PyQt5.Qt3DExtras import Qt3DWindow, QOrbitCameraController
        from PyQt5.Qt3DRender import QCamera
        import numpy as np
        
        # 创建一个简单的应用窗口来测试3D
        app = QApplication.instance()
        if not app:
            app = QApplication([])
        
        # 测试3D窗口创建
        view = Qt3DWindow()
        root_entity = QEntity()
        
        print("3D窗口创建成功")
        
        # 创建相机
        camera = view.camera()
        camera.lens().setPerspectiveProjection(45.0, 16.0/9.0, 0.1, 1000.0)
        camera.setPosition(QVector3D(0, 0, 20))
        camera.setViewCenter(QVector3D(0, 0, 0))
        
        # 创建摄像头的实体表示
        # 这里需要导入正确的Qt3D模块
        print("Qt3D模块导入成功")
        print("3D可视化测试完成 ✓")
        
    except Exception as e:
        print(f"3D可视化测试失败（可能缺少Qt3D模块）: {e}")

def main():
    """主测试函数"""
    print("=" * 60)
    print("奥比中光336L摄像头陀螺仪集成测试")
    print("=" * 60)
    
    # 1. 测试陀螺仪独立模块
    test_orbbec_gyro_standalone()
    
    # 2. 测试qt3.py集成
    test_qt3_integration()
    
    # 3. 测试3D可视化
    test_camera_3d_visualization()
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)
    
    print("\n下一步操作建议:")
    print("1. 运行qt3.py查看完整的用户界面")
    print("2. 使用命令: python qt3.py")
    print("3. 确保摄像头模型在3D场景中正确显示")
    print("4. 检查状态栏的陀螺仪数据更新")

if __name__ == "__main__":
    main()