import numpy as np
import open3d as o3d
import time
import threading
from queue import Queue
import cv2
from pyquaternion import Quaternion

# 尝试导入奥比中光SDK
try:
    from pyorbbemaa import pyorbbemaa as orbbec
except ImportError:
    print("请确保正确安装奥比中光Python SDK")
    print("可以从奥比中光官网下载对应的Python SDK包")
    exit()

class OrbbecIMUVisualizer:
    def __init__(self):
        # 初始化设备
        self.device = None
        self.pipeline = None
        self.imu_queue = Queue(maxsize=100)
        self.running = False
        
        # 姿态数据
        self.orientation = Quaternion()  # 当前四元数姿态
        self.position = np.zeros(3)      # 位置（积分得到，可能有漂移）
        self.velocity = np.zeros(3)       # 速度
        
        # 时间戳
        self.last_imu_time = None
        
        # 创建可视化窗口
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="奥比中光 IMU 3D姿态", width=1024, height=768)
        
        # 创建3D模型
        self.setup_3d_models()
        
    def setup_3d_models(self):
        """设置3D显示模型"""
        
        # 1. 创建一个坐标系
        self.coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.5, origin=[0, 0, 0])
        
        # 2. 创建一个立方体代表设备
        self.cube = o3d.geometry.TriangleMesh.create_box(width=0.2, height=0.1, depth=0.3)
        self.cube.paint_uniform_color([0.5, 0.5, 0.8])  # 浅蓝色
        
        # 将立方体中心移到原点
        self.cube.translate([-0.1, -0.05, -0.15])
        
        # 3. 添加一些标记点来指示方向
        # 在立方体上添加一个红色小球表示X轴正向
        self.sphere_x = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
        self.sphere_x.paint_uniform_color([1, 0, 0])
        self.sphere_x.translate([0.15, 0, 0])
        
        # 绿色小球表示Y轴正向
        self.sphere_y = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
        self.sphere_y.paint_uniform_color([0, 1, 0])
        self.sphere_y.translate([0, 0.1, 0])
        
        # 蓝色小球表示Z轴正向
        self.sphere_z = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
        self.sphere_z.paint_uniform_color([0, 0, 1])
        self.sphere_z.translate([0, 0, 0.2])
        
        # 将所有几何体组合
        self.models = [
            self.coordinate_frame,
            self.cube,
            self.sphere_x,
            self.sphere_y,
            self.sphere_z
        ]
        
        # 添加到可视化器
        for model in self.models:
            self.vis.add_geometry(model)
            
        # 添加轨迹线（用于显示运动轨迹）
        self.trajectory_points = []
        self.trajectory_line = o3d.geometry.LineSet()
        self.trajectory_line.paint_uniform_color([1, 0.5, 0])  # 橙色
        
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
    
    def imu_data_callback(self):
        """IMU数据回调函数（在独立线程中运行）"""
        while self.running:
            try:
                # 获取IMU帧
                imu_frame = self.pipeline.wait_for_imu_frame(100)  # 超时100ms
                
                if imu_frame is not None:
                    # 获取IMU数据
                    imu_data = {
                        'timestamp': time.time(),
                        'accel': np.array([
                            imu_frame.accel[0],
                            imu_frame.accel[1],
                            imu_frame.accel[2]
                        ]),
                        'gyro': np.array([
                            imu_frame.gyro[0],
                            imu_frame.gyro[1],
                            imu_frame.gyro[2]
                        ]) * np.pi / 180  # 转换为弧度
                    }
                    
                    # 放入队列
                    if not self.imu_queue.full():
                        self.imu_queue.put(imu_data)
                        
            except Exception as e:
                # 超时或其他异常，继续运行
                pass
    
    def process_imu_data(self, imu_data):
        """处理IMU数据，更新姿态"""
        current_time = imu_data['timestamp']
        
        if self.last_imu_time is None:
            self.last_imu_time = current_time
            return
        
        # 计算时间差
        dt = current_time - self.last_imu_time
        if dt <= 0 or dt > 0.1:  # 防止时间跳跃
            self.last_imu_time = current_time
            return
        
        # 获取IMU数据
        accel = imu_data['accel']
        gyro = imu_data['gyro']
        
        # 1. 使用陀螺仪更新姿态（四元数积分）
        # 角速度转换为四元数变化率
        gyro_quat = Quaternion(scalar=0, vector=gyro)
        delta_quat = Quaternion(scalar=1, vector=0.5 * gyro * dt)
        self.orientation = self.orientation * delta_quat
        self.orientation = self.orientation.normalised
        
        # 2. 使用加速度计进行倾角修正（互补滤波）
        # 仅在运动较小时进行修正
        if np.linalg.norm(gyro) < 0.5:  # 角速度阈值
            # 从加速度计算重力方向
            accel_norm = accel / np.linalg.norm(accel)
            
            # 期望的重力方向（在世界坐标系中是[0,0,1]）
            expected_gravity = np.array([0, 0, 1])
            
            # 将期望重力方向旋转到当前姿态下
            expected_gravity_body = self.orientation.conjugate.rotate(expected_gravity)
            
            # 计算误差
            error = np.cross(accel_norm, expected_gravity_body)
            
            # 修正姿态（简单的互补滤波）
            correction = Quaternion(scalar=1, vector=0.01 * error)
            self.orientation = self.orientation * correction
            self.orientation = self.orientation.normalised
        
        # 3. 积分加速度得到速度和位置（会有漂移）
        # 去除重力影响
        gravity = np.array([0, 0, 9.8])  # 重力加速度
        accel_world = self.orientation.rotate(accel) - gravity
        
        # 简单的积分（实际应用中需要用更好的滤波算法）
        self.velocity += accel_world * dt
        self.position += self.velocity * dt
        
        # 记录轨迹点（每10帧记录一次）
        if len(self.trajectory_points) % 10 == 0:
            self.trajectory_points.append(self.position.copy())
            if len(self.trajectory_points) > 100:  # 保留最近100个点
                self.trajectory_points.pop(0)
        
        self.last_imu_time = current_time
    
    def update_visualization(self):
        """更新可视化显示"""
        
        # 创建设备模型的变换矩阵
        transform = np.eye(4)
        
        # 设置旋转（从四元数）
        transform[:3, :3] = self.orientation.rotation_matrix
        
        # 设置位置
        transform[:3, 3] = self.position
        
        # 应用变换到设备模型
        self.cube.transform(transform)
        self.sphere_x.transform(transform)
        self.sphere_y.transform(transform)
        self.sphere_z.transform(transform)
        
        # 更新轨迹线
        if len(self.trajectory_points) > 1:
            points = np.array(self.trajectory_points)
            lines = [[i, i+1] for i in range(len(points)-1)]
            self.trajectory_line.points = o3d.utility.Vector3dVector(points)
            self.trajectory_line.lines = o3d.utility.Vector2iVector(lines)
            
        # 更新可视化器
        self.vis.update_geometry(self.cube)
        self.vis.update_geometry(self.sphere_x)
        self.vis.update_geometry(self.sphere_y)
        self.vis.update_geometry(self.sphere_z)
        self.vis.update_geometry(self.trajectory_line)
        
        # 渲染
        self.vis.poll_events()
        self.vis.update_renderer()
    
    def run(self):
        """运行主循环"""
        
        # 初始化设备
        if not self.init_device():
            print("设备初始化失败")
            return
        
        self.running = True
        
        # 启动IMU数据采集线程
        imu_thread = threading.Thread(target=self.imu_data_callback)
        imu_thread.daemon = True
        imu_thread.start()
        
        # 设置视角
        view_control = self.vis.get_view_control()
        view_control.set_front([1, 1, 1])
        view_control.set_lookat([0, 0, 0])
        view_control.set_up([0, 0, 1])
        view_control.set_zoom(2.0)
        
        print("开始实时显示3D姿态...")
        print("按 'Q' 或 'ESC' 退出")
        
        # 主循环
        fps_counter = 0
        fps_time = time.time()
        
        try:
            while self.running:
                # 处理所有待处理的IMU数据
                while not self.imu_queue.empty():
                    imu_data = self.imu_queue.get()
                    self.process_imu_data(imu_data)
                
                # 更新可视化
                self.update_visualization()
                
                # 计算并显示FPS
                fps_counter += 1
                if time.time() - fps_time >= 1.0:
                    print(f"FPS: {fps_counter}, 位置: [{self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f}]")
                    fps_counter = 0
                    fps_time = time.time()
                
                # 检查退出条件
                if not self.vis.poll_events():
                    break
                    
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        self.running = False
        time.sleep(0.5)  # 等待线程结束
        
        if self.pipeline:
            self.pipeline.stop()
        if self.device:
            self.device.close()
        self.vis.destroy_window()
        print("程序已退出")

# 备用模拟模式（如果没有真实设备）
class IMUSimulator:
    """模拟IMU数据用于测试"""
    def __init__(self):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="模拟 IMU 3D姿态", width=1024, height=768)
        
        # 创建3D模型
        self.coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        self.cube = o3d.geometry.TriangleMesh.create_box(width=0.2, height=0.1, depth=0.3)
        self.cube.paint_uniform_color([0.5, 0.5, 0.8])
        self.cube.translate([-0.1, -0.05, -0.15])
        
        self.vis.add_geometry(self.coordinate_frame)
        self.vis.add_geometry(self.cube)
        
        self.angle = 0
        self.position = np.zeros(3)
        
    def run(self):
        print("运行模拟模式 - 自动旋转")
        print("按 'Q' 或 'ESC' 退出")
        
        while True:
            # 模拟旋转
            self.angle += 0.02
            R = self.cube.get_rotation_matrix_from_xyz((self.angle, self.angle * 0.5, 0))
            self.cube.rotate(R, center=(0, 0, 0))
            
            # 模拟移动
            self.position[0] = np.sin(self.angle * 0.5) * 0.5
            self.position[1] = np.cos(self.angle * 0.3) * 0.3
            self.cube.translate(self.position - self.cube.get_center())
            
            self.vis.update_geometry(self.cube)
            self.vis.poll_events()
            self.vis.update_renderer()
            
            time.sleep(0.01)
            
            if not self.vis.poll_events():
                break
        
        self.vis.destroy_window()

if __name__ == "__main__":
    print("奥比中光 IMU 3D姿态实时显示程序")
    print("-" * 40)
    
    # 尝试使用真实设备
    visualizer = OrbbecIMUVisualizer()
    
    try:
        visualizer.run()
    except Exception as e:
        print(f"运行失败: {e}")
        print("\n是否要运行模拟模式? (y/n): ", end="")
        if input().lower() == 'y':
            simulator = IMUSimulator()
            simulator.run()