import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt
from orbbec_gyro import OrbbecGyroManager

class CameraIMUViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.initCamera()
        self.imu_manager = OrbbecGyroManager(simulate_mode=False)
        self.imu_data = {'pitch': 0, 'yaw': 0, 'roll': 0, 
                        'gyro_x': 0, 'gyro_y': 0, 'gyro_z': 0,
                        'accel_x': 0, 'accel_y': 0, 'accel_z': 0}
        
        # 设置定时器
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.updateFrame)
        self.timer.start(30)  # 30ms更新一次
        
    def initUI(self):
        self.setWindowTitle('摄像头+IMU实时显示')
        self.setGeometry(100, 100, 800, 600)
        
        # 摄像头显示区域
        self.camera_label = QLabel(self)
        self.camera_label.setAlignment(Qt.AlignCenter)
        
        # IMU数据显示区域
        self.imu_label = QLabel(self)
        self.imu_label.setAlignment(Qt.AlignCenter)
        
        # 布局
        layout = QVBoxLayout()
        layout.addWidget(self.camera_label)
        layout.addWidget(self.imu_label)
        self.setLayout(layout)
        
    def initCamera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("无法打开摄像头")
            return
            
    def updateFrame(self):
        # 读取摄像头帧
        ret, frame = self.cap.read()
        if not ret:
            return
            
        # 更新IMU数据
        self.imu_manager.update_gyro_data()
        status = self.imu_manager.get_status()
        
        # 填充IMU数据
        self.imu_data = {
            'pitch': status['pitch'],
            'yaw': status['yaw'],
            'roll': status['roll'],
            'gyro_x': status['gyro_rates'][0],
            'gyro_y': status['gyro_rates'][1],
            'gyro_z': status['gyro_rates'][2],
            'accel_x': status['acceleration'][0],
            'accel_y': status['acceleration'][1],
            'accel_z': status['acceleration'][2]
        }
        
        # 根据IMU数据旋转图像
        rows, cols = frame.shape[:2]
        M = cv2.getRotationMatrix2D((cols/2, rows/2), self.imu_data['yaw'], 1)
        rotated = cv2.warpAffine(frame, M, (cols, rows))
        
        # 转换为Qt图像格式并显示
        rgb_image = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.camera_label.setPixmap(QPixmap.fromImage(qt_image))
        
        # 更新IMU数据显示
        imu_text = f"角度 - Pitch: {self.imu_data['pitch']:.2f}°, Yaw: {self.imu_data['yaw']:.2f}°, Roll: {self.imu_data['roll']:.2f}°\n" \
                   f"角速度 - X: {self.imu_data['gyro_x']:.2f}, Y: {self.imu_data['gyro_y']:.2f}, Z: {self.imu_data['gyro_z']:.2f} rad/s\n" \
                   f"加速度 - X: {self.imu_data['accel_x']:.2f}, Y: {self.imu_data['accel_y']:.2f}, Z: {self.imu_data['accel_z']:.2f} m/s²"
        self.imu_label.setText(imu_text)
        
    def closeEvent(self, event):
        self.imu_manager.close()
        self.cap.release()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    viewer = CameraIMUViewer()
    viewer.show()
    sys.exit(app.exec_())