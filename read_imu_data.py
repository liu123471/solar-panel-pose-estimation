import numpy as np
import time
import threading
from queue import Queue
from pyquaternion import Quaternion

# 尝试导入奥比中光SDK
try:
    from pyorbbemaa import pyorbbemaa as orbbec
except ImportError:
    print("请确保正确安装奥比中光Python SDK")
    print("可以从奥比中光官网下载对应的Python SDK包")
    exit()

class SimpleIMUReader:
    def __init__(self):
        self.device = None
        self.pipeline = None
        self.running = False
        
    def init_device(self):
        """初始化奥比中光设备"""
        try:
            # 获取设备列表
            device_list = orbbec.get_device_list()
            if len(device_list) == 0:
                print("未找到奥比中光设备")
                return False
            
            # 打开第一个设备
            self.device = orbbec.Device(device_list[0])
            print(f"成功打开设备: {device_list[0]}")
            
            # 创建pipeline
            self.pipeline = orbbec.Pipeline(self.device)
            
            # 配置IMU流
            config = orbbec.Config()
            config.enable_stream(orbbec.OBStreamType.OB_STREAM_IMU)
            
            # 启动pipeline
            self.pipeline.start(config)
            print("IMU流已启动")
            
            return True
            
        except Exception as e:
            print(f"初始化设备失败: {e}")
            return False
    
    def read_imu_data(self):
        """读取并打印IMU数据"""
        while self.running:
            try:
                # 获取IMU帧
                imu_frame = self.pipeline.wait_for_imu_frame(100)  # 超时100ms
                
                if imu_frame is not None:
                    print("\n--- IMU数据 ---")
                    print(f"时间戳: {time.strftime('%H:%M:%S', time.localtime())}.{int(time.time() % 1 * 1000):03d}")
                    print(f"加速度 (m/s²): X={imu_frame.accel[0]:.2f}, Y={imu_frame.accel[1]:.2f}, Z={imu_frame.accel[2]:.2f}")
                    print(f"角速度 (deg/s): X={imu_frame.gyro[0]:.2f}, Y={imu_frame.gyro[1]:.2f}, Z={imu_frame.gyro[2]:.2f}")
                    
            except Exception as e:
                # 超时或其他异常，继续运行
                pass
    
    def run(self):
        """运行IMU数据读取"""
        if not self.init_device():
            print("设备初始化失败")
            return
        
        self.running = True
        
        print("\n开始读取IMU数据...")
        print("按 Ctrl+C 停止\n")
        
        try:
            self.read_imu_data()
        except KeyboardInterrupt:
            print("\n停止读取")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        self.running = False
        
        if self.pipeline:
            self.pipeline.stop()
        if self.device:
            self.device.close()
        print("程序已退出")

if __name__ == "__main__":
    print("奥比中光 IMU 数据读取程序")
    print("-" * 40)
    
    reader = SimpleIMUReader()
    reader.run()