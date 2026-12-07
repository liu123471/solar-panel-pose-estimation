#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
详细测试奥比中光336L摄像头陀螺仪功能集成到qt3.py
"""

import sys
import os
sys.path.append('.')

try:
    import orbbec_gyro
    print("✅ 成功导入orbbec_gyro模块")
    
    # 测试陀螺仪管理器
    print("\n🔧 测试陀螺仪管理器...")
    try:
        gyro_manager = orbbec_gyro.OrbbecGyroManager(simulate_mode=False)
        print("   ✅ 陀螺仪管理器创建成功")
        
        # 检查连接状态
        connected = gyro_manager.is_device_connected()
        status_msg = gyro_manager.get_status_message()
        print(f"   📡 连接状态: {connected}")
        print(f"   📝 状态消息: {status_msg}")
        
        # 尝试获取陀螺仪数据
        print("\n📊 测试陀螺仪数据获取...")
        try:
            imu_data = gyro_manager.get_imu_data()
            if imu_data:
                print(f"   ✅ 成功获取IMU数据")
                print(f"   📈 加速度: ({imu_data[0]:.3f}, {imu_data[1]:.3f}, {imu_data[2]:.3f})")
                print(f"   🔄 角速度: ({imu_data[3]:.3f}, {imu_data[4]:.3f}, {imu_data[5]:.3f})")
                print(f"   🧭 磁力计: ({imu_data[6]:.3f}, {imu_data[7]:.3f}, {imu_data[8]:.3f})")
            else:
                print("   ⚠️ 陀螺仪数据为空")
        except Exception as e:
            print(f"   ❌ 获取陀螺仪数据失败: {e}")
        
        # 测试姿态数据
        print("\n🎯 测试姿态数据获取...")
        try:
            orientation = gyro_manager.get_orientation()
            if orientation:
                print(f"   ✅ 成功获取姿态数据")
                print(f"   🧭 姿态: ({orientation[0]:.3f}, {orientation[1]:.3f}, {orientation[2]:.3f})")
                
                # 转换为欧拉角
                roll, pitch, yaw = gyro_manager.get_euler_angles()
                print(f"   📐 欧拉角 - 滚转: {roll:.1f}°, 俯仰: {pitch:.1f}°, 偏航: {yaw:.1f}°")
            else:
                print("   ⚠️ 姿态数据为空")
        except Exception as e:
            print(f"   ❌ 获取姿态数据失败: {e}")
            
    except Exception as e:
        print(f"   ❌ 创建陀螺仪管理器失败: {e}")
        print("   尝试使用模拟模式...")
        try:
            gyro_manager = orbbec_gyro.OrbbecGyroManager(simulate_mode=True)
            print("   ✅ 模拟模式陀螺仪管理器创建成功")
            print(f"   📡 连接状态: {gyro_manager.is_device_connected()}")
            print(f"   📝 状态消息: {gyro_manager.get_status_message()}")
            
            # 测试模拟数据
            print("\n🔄 测试模拟陀螺仪数据...")
            imu_data = gyro_manager.get_imu_data()
            orientation = gyro_manager.get_orientation()
            roll, pitch, yaw = gyro_manager.get_euler_angles()
            
            print(f"   📈 IMU数据: {imu_data}")
            print(f"   🧭 姿态: {orientation}")
            print(f"   📐 欧拉角: 滚转={roll:.1f}°, 俯仰={pitch:.1f}°, 偏航={yaw:.1f}°")
            
        except Exception as e2:
            print(f"   ❌ 模拟模式也失败: {e2}")
    
    print("\n📋 检查qt3.py中陀螺仪相关的功能...")
    with open('qt3.py', 'r', encoding='utf-8') as f:
        content = f.read()
        gyro_methods = [
            'import orbbec_gyro',
            'self.gyro_manager',
            'setup_gyro_monitor',
            'update_camera_pose_from_gyro',
            'OrbbecGyroManager',
            'get_euler_angles'
        ]
        
        for method in gyro_methods:
            if method in content:
                print(f"   ✅ 包含: {method}")
            else:
                print(f"   ❌ 缺失: {method}")
    
    print("\n🎯 测试摄像头模型3D显示...")
    # 测试3D显示功能
    try:
        # 验证3D显示组件
        if 'add_camera_model' in content and 'glWidget.addItem' in content:
            print("   ✅ 3D摄像头模型组件已集成")
        else:
            print("   ⚠️  3D摄像头模型组件可能未正确集成")
            
        if 'setup_3d_view' in content:
            print("   ✅ 3D视图设置函数存在")
        else:
            print("   ❌ 缺少3D视图设置函数")
            
    except Exception as e:
        print(f"   ❌ 3D显示测试失败: {e}")
    
    print("\n📊 测试数据流...")
    # 检查数据流功能
    if 'timer.timeout.connect(self.update_camera_pose_from_gyro)' in content:
        print("   ✅ 陀螺仪数据定时更新已连接")
    else:
        print("   ❌ 陀螺仪数据定时更新未连接")
    
    print("\n✅ 测试完成！")
    
except ImportError as e:
    print(f"❌ 导入模块失败: {e}")
    print("请确保orbbec_gyro.py文件存在")
except Exception as e:
    print(f"❌ 测试过程中出现错误: {e}")

print("\n" + "="*60)
print("建议:")
print("1. 运行 'python qt3.py' 启动应用程序")
print("2. 检查界面中是否有摄像头3D模型")
print("3. 查看状态栏是否有陀螺仪状态信息")
print("4. 观察摄像头模型是否会根据陀螺仪数据旋转")
print("="*60)