import numpy as np
from pyquaternion import Quaternion
from orbbec_gyro import OrbbecIMUVisualizer
import time

class IMUDataReader(OrbbecIMUVisualizer):
    """简化版IMU数据读取器"""
    def __init__(self):
        super().__init__()
        self.imu_data_log = []
        
    def process_imu_data(self, imu_data):
        """重写数据处理方法只记录数据不进行可视化"""
        self.imu_data_log.append(imu_data)
        print(f"IMU数据: 加速度={imu_data['accel']}, 陀螺仪={imu_data['gyro']}")
        
def main():
    print("启动奥比中光IMU数据读取...")
    
    reader = IMUDataReader()
    
    if not reader.init_device():
        print("无法初始化Orbbec设备")
        return
    
    reader.running = True
    
    # 启动IMU数据采集线程
    imu_thread = threading.Thread(target=reader.imu_data_callback)
    imu_thread.daemon = True
    imu_thread.start()
    
    print("开始采集IMU数据，按Ctrl+C停止...")
    
    try:
        while reader.running:
            time.sleep(0.1)
            # 处理所有待处理的IMU数据
            while not reader.imu_queue.empty():
                imu_data = reader.imu_queue.get()
                reader.process_imu_data(imu_data)
                
    except KeyboardInterrupt:
        print("\n停止采集")
        
        # 保存采集的数据
        if len(reader.imu_data_log) > 0:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"imu_data_{timestamp}.csv"
            
            with open(filename, 'w') as f:
                f.write("timestamp,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z\n")
                for data in reader.imu_data_log:
                    f.write(f"{data['timestamp']},")
                    f.write(f"{data['accel'][0]},{data['accel'][1]},{data['accel'][2]},")
                    f.write(f"{data['gyro'][0]},{data['gyro'][1]},{data['gyro'][2]}\n")
            
            print(f"已保存{len(reader.imu_data_log)}条IMU数据到{filename}")
    
    finally:
        reader.cleanup()

if __name__ == "__main__":
    import threading
    main()