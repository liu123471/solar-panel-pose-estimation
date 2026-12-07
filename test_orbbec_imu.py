#!/usr/bin/env python3
# 奥比中光IMU数据测试脚本

from orbbec_gyro import OrbbecGyroManager
import time

def main():
    print("启动奥比中光IMU数据读取测试...")
    gyro = OrbbecGyroManager(simulate_mode=False)  # 设为False将尝试连接真实设备
    
    try:
        while True:
            # 更新数据
            gyro.update_gyro_data()
            
            # 获取状态
            status = gyro.get_status()
            
            print("\nIMU数据:")
            print(f"  角度: Pitch={status['pitch']:.2f}°, Yaw={status['yaw']:.2f}°, Roll={status['roll']:.2f}°")
            print(f"  角速度: X={status['gyro_rates'][0]:.2f}, Y={status['gyro_rates'][1]:.2f}, Z={status['gyro_rates'][2]:.2f} °/s")
            print(f"  加速度: X={status['acceleration'][0]:.2f}, Y={status['acceleration'][1]:.2f}, Z={status['acceleration'][2]:.2f} m/s^2")
            
            time.sleep(0.5)  # 0.5秒更新一次
            
    except KeyboardInterrupt:
        print("\n停止IMU数据读取...")
    finally:
        gyro.close()

if __name__ == "__main__":
    main()