"""
光伏板位姿估计与IMU姿态融合系统
支持摄像头/视频文件的实时位姿估计，同时显示奥比中光IMU姿态

新增功能：
1. STL模型导入：支持加载任意STL文件作为3D模型，并显示在光伏板3D视图中。
2. 手动调整：提供平移、旋转、缩放的滑块和微调框，可实时调整STL模型的位置、姿态和大小。
3. IMU数据同步：STL模型可读取奥比中光SDK中的IMU数据，并随着IMU姿态变化实时更新。
4. 组合变换：手动调整参数与IMU旋转矩阵结合，实现精确的模型姿态控制。
5. 一体化界面：STL模型和IMU数据面板集成在光伏板检测标签页，IMU标签页仅显示姿态指示器。

使用说明：
- 在“光伏板位姿估计”标签页中，点击“加载STL文件”按钮选择STL模型。
- 使用平移、旋转、缩放控件手动调整模型。
- 启动IMU后，STL模型将随IMU姿态自动旋转，同时IMU标签页中的红色立方体也会同步旋转。
- 点击“重置调整”可将手动参数恢复默认。
- 启动摄像头检测光伏板姿态，STL模型可同时显示IMU姿态。
"""

import sys
import os
import cv2
import numpy as np
import time
import random
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QWidget, QComboBox,
                             QGroupBox, QStatusBar, QSplitter, QTabWidget,
                             QSlider, QDoubleSpinBox, QSpinBox)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QMatrix4x4
from solar_panel_pose_estimation import SolarPanelPoseEstimator
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import GLViewWidget
from pyqtgraph.Transform3D import Transform3D
from pyorbbecsdk import *
import pyqtgraph as pg
from stl import mesh

# -------------------------- 配置参数 --------------------------
ALPHA = 0.96  # 互补滤波系数
STL_MODEL_PATH = r"C:\Users\a1815\Desktop\圆摄像头.STL"  # 你的STL文件路径
# ------------------------------------------------------------

class CustomAxisItem(gl.GLGraphicsItem.GLGraphicsItem):
    """自定义坐标轴Item，可以设置线宽和箭头"""
    def __init__(self, size=1.0, width=1.0, add_arrows=False):
        super().__init__()
        self.size = size
        self.width = width
        self.add_arrows = add_arrows
        self.setup()

    def setup(self):
        s = self.size
        w = self.width
        
        # 轴线
        self.x_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [s, 0, 0]]), color=(1, 0, 0, 1), width=w, antialias=True)
        self.y_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, s, 0]]), color=(0, 1, 0, 1), width=w, antialias=True)
        self.z_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, 0, s]]), color=(0, 0, 1, 1), width=w, antialias=True)

        if self.add_arrows:
            # 箭头 (线段)
            arrow_size = s * 0.15
            w_arrow = self.width * 0.6
            
            # X轴箭头
            x_tip = np.array([s, 0, 0])
            x_p1 = np.array([s - arrow_size, arrow_size, 0])
            x_p2 = np.array([s - arrow_size, -arrow_size, 0])
            self.x_arrow1 = gl.GLLinePlotItem(pos=np.array([x_tip, x_p1]), color=(1, 0, 0, 1), width=w_arrow, antialias=True)
            self.x_arrow2 = gl.GLLinePlotItem(pos=np.array([x_tip, x_p2]), color=(1, 0, 0, 1), width=w_arrow, antialias=True)

            # Y轴箭头
            y_tip = np.array([0, s, 0])
            y_p1 = np.array([arrow_size, s - arrow_size, 0])
            y_p2 = np.array([-arrow_size, s - arrow_size, 0])
            self.y_arrow1 = gl.GLLinePlotItem(pos=np.array([y_tip, y_p1]), color=(0, 1, 0, 1), width=w_arrow, antialias=True)
            self.y_arrow2 = gl.GLLinePlotItem(pos=np.array([y_tip, y_p2]), color=(0, 1, 0, 1), width=w_arrow, antialias=True)

            # Z轴箭头
            z_tip = np.array([0, 0, s])
            z_p1 = np.array([0, arrow_size, s - arrow_size])
            z_p2 = np.array([0, -arrow_size, s - arrow_size])
            self.z_arrow1 = gl.GLLinePlotItem(pos=np.array([z_tip, z_p1]), color=(0, 0, 1, 1), width=w_arrow, antialias=True)
            self.z_arrow2 = gl.GLLinePlotItem(pos=np.array([z_tip, z_p2]), color=(0, 0, 1, 1), width=w_arrow, antialias=True)

    def setSize(self, size):
        self.size = size
        self.setup()
        self.update()

    def paint(self):
        self.x_axis.paint()
        self.y_axis.paint()
        self.z_axis.paint()
        if self.add_arrows:
            self.x_arrow1.paint()
            self.x_arrow2.paint()
            self.y_arrow1.paint()
            self.y_arrow2.paint()
            self.z_arrow1.paint()
            self.z_arrow2.paint()

class VideoThread(QThread):
    frame_processed = pyqtSignal(np.ndarray, dict)
    
    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator
        self.video_source = 0
        self.running = False
        self.cap = None
        
    def set_video_source(self, source): 
        self.video_source = source
        
    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            print(f"无法打开视频源: {self.video_source}")
            return
        
        target_fps = 20.0  # 降低帧率以减少负载
        frame_delay = 1.0 / target_fps
        skip_next = False  # 是否跳过下一帧的检测
        
        while self.running:
            start_time = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break
            
            if skip_next:
                # 跳过检测，只发送原始帧
                self.frame_processed.emit(frame, {})
                skip_next = False
            else:
                # 正常检测
                corners = self.estimator.detect_corners(frame)
                if corners is None:
                    self.frame_processed.emit(frame, {})
                else:
                    rotation_matrix, tvec = self.estimator.estimate_pose(corners)
                    if rotation_matrix is None:
                        self.frame_processed.emit(frame, {})
                    else:
                        params = self.estimator.calculate_pose_parameters(rotation_matrix, tvec)
                        params['rotation_matrix'] = rotation_matrix
                        params['tvec'] = tvec
                        result_frame, _ = self.estimator.visualize_results(frame.copy(), corners, rotation_matrix, tvec)
                        self.frame_processed.emit(result_frame, params)
            
            # 控制帧率并决定是否跳过下一帧
            elapsed = time.time() - start_time
            if elapsed > frame_delay * 1.5:
                # 处理时间过长，跳过下一帧检测
                skip_next = True
            else:
                skip_next = False
            
            sleep_time = max(0, frame_delay - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
                
        self.cap.release()
        
    def stop(self):
        self.running = False
        self.wait()

class IMUThread(QThread):
    imu_data_updated = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.running = False
        self.pipeline = None
        self.pitch = 0.0
        self.roll = 0.0
        self.yaw = 0.0
        self.last_time = None
        
    def init_pipeline(self):
        try:
            config = Config()
            self.pipeline = Pipeline()
            device = self.pipeline.get_device()
            
            # 检查传感器
            device.get_sensor(OBSensorType.ACCEL_SENSOR)
            device.get_sensor(OBSensorType.GYRO_SENSOR)
            
            config.enable_accel_stream()
            config.enable_gyro_stream()
            config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            self.pipeline.start(config)
            return True
        except Exception as e:
            print(f"IMU初始化失败: {e}")
            return False
            
    def complementary_filter(self, ax, ay, az, gx, gy, gz, dt):
        # 加速度计计算姿态
        pitch_acc = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
        roll_acc = np.arctan2(ay, az)
        
        # 陀螺仪积分
        self.pitch += gx * dt
        self.roll += gy * dt
        self.yaw += gz * dt
        
        # 融合
        self.pitch = ALPHA * self.pitch + (1 - ALPHA) * pitch_acc
        self.roll = ALPHA * self.roll + (1 - ALPHA) * roll_acc
        
    def run(self):
        self.running = True
        if not self.init_pipeline():
            return
            
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(100)
                if frames is None:
                    continue
                    
                # 时间差
                current_time = frames.get_timestamp() / 1000.0
                if self.last_time is None:
                    self.last_time = current_time
                    continue
                    
                dt = current_time - self.last_time
                self.last_time = current_time
                
                # 获取IMU帧
                accel_frame = frames.get_frame(OBFrameType.ACCEL_FRAME)
                accel_frame = accel_frame.as_accel_frame()
                gyro_frame = frames.get_frame(OBFrameType.GYRO_FRAME)
                gyro_frame = gyro_frame.as_gyro_frame()
                
                if accel_frame is None or gyro_frame is None:
                    continue
                    
                # 提取数据
                ax, ay, az = accel_frame.get_x(), accel_frame.get_y(), accel_frame.get_z()
                gx, gy, gz = gyro_frame.get_x(), gyro_frame.get_y(), gyro_frame.get_z()
                
                # 互补滤波
                self.complementary_filter(ax, ay, az, gx, gy, gz, dt)
                
                # 发射数据
                imu_data = {
                    'accel': {'x': ax, 'y': ay, 'z': az},
                    'gyro': {'x': gx, 'y': gy, 'z': gz},
                    'euler': {
                        'pitch': self.pitch * 180 / np.pi,
                        'roll': self.roll * 180 / np.pi,
                        'yaw': self.yaw * 180 / np.pi
                    },
                    'rotation_matrix': self.euler_to_rotation_matrix(self.pitch, self.roll, self.yaw)
                }
                self.imu_data_updated.emit(imu_data)
                
            except Exception as e:
                pass
                
    def euler_to_rotation_matrix(self, pitch, roll, yaw):
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                       [np.sin(yaw),  np.cos(yaw), 0],
                       [0,            0,           1]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                       [0,             1, 0],
                       [-np.sin(pitch),0, np.cos(pitch)]])
        Rx = np.array([[1, 0,              0],
                       [0, np.cos(roll), -np.sin(roll)],
                       [0, np.sin(roll),  np.cos(roll)]])
        return Rz @ Ry @ Rx
        
    def stop(self):
        self.running = False
        if self.pipeline:
            self.pipeline.stop()
        self.wait()

class SolarPanelPoseApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("光伏板位姿估计与IMU姿态融合系统")
        self.setGeometry(100, 100, 1800, 1000)
        
        # 初始化光伏板估计器
        self.estimator = SolarPanelPoseEstimator(panel_length=0.35, panel_width=0.24, panel_height=0.015)
        
        # 状态标志
        self.calibrated = False
        self.video_thread = None
        self.imu_thread = None
        
        # 3D模型
        self.panel_models = []          # 8个光伏板模型列表（外围一圈）
        self.panel_axes = None          # 单个坐标轴（可选）
        self.panel_cells = []           # 所有板的小矩形（扁平列表）
        self.camera_model = None
        # 波形图数据
        self.position_history = {'t': [], 'x': [], 'y': [], 'z': []}
        self.max_history = 150
        # 网格布局参数
        self.grid_rows = 3
        self.grid_cols = 3
        self.panel_offsets = []         # 每个板的基准偏移 (x, y, z)
        self.last_wave_z = 0.0          # 上一次波浪高度，用于计算增量
        # 每个板的波浪姿态参数
        self.panel_wave_params = []     # 列表，每个元素为字典，包含相位偏移、俯仰、滚转、速度等
        
        # STL模型手动调整参数
        self.stl_translation = [0.0, 0.0, 0.0]  # X, Y, Z 平移
        self.stl_rotation = [0.0, 0.0, 0.0]     # 俯仰, 滚转, 偏航 (度)
        self.stl_scale = 1.0                    # 缩放因子
        self.last_imu_rotation_matrix = None    # 最新的IMU旋转矩阵
        self.stl_manual_transform = np.eye(4)   # 手动调整的变换矩阵
        
        self.init_ui()
        self.setup_3d_views()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # 控制面板
        control_group = QGroupBox("控制面板")
        control_layout = QHBoxLayout(control_group)
        
        self.calibrate_btn = QPushButton("相机标定")
        self.calibrate_btn.clicked.connect(self.calibrate_camera)
        control_layout.addWidget(self.calibrate_btn)
        
        self.load_model_btn = QPushButton("加载角点模型")
        self.load_model_btn.clicked.connect(self.load_model)
        control_layout.addWidget(self.load_model_btn)
        
        self.source_combo = QComboBox()
        self.source_combo.addItems(["摄像头", "视频文件"])
        control_layout.addWidget(self.source_combo)
        
        self.start_btn = QPushButton("开始检测")
        self.start_btn.clicked.connect(self.toggle_detection)
        control_layout.addWidget(self.start_btn)
        
        self.imu_btn = QPushButton("启动IMU")
        self.imu_btn.clicked.connect(self.toggle_imu)
        control_layout.addWidget(self.imu_btn)
        
        main_layout.addWidget(control_group)
        
        # 创建标签页
        tab_widget = QTabWidget()
        
        # 标签页1：光伏板检测
        solar_tab = QWidget()
        solar_layout = QVBoxLayout(solar_tab)
        
        display_splitter = QSplitter(Qt.Horizontal)
        
        # 左侧：视频显示
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        self.video_label = QLabel("视频流将显示在这里")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("border: 1px solid gray; background-color: black;")
        left_layout.addWidget(self.video_label, 1)
        
        self.pose_label = QLabel("位姿信息将显示在这里")
        self.pose_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.pose_label.setStyleSheet("font-size: 12pt; padding: 5px; border: 1px solid gray;")
        self.pose_label.setFixedHeight(150)
        left_layout.addWidget(self.pose_label)
        
        display_splitter.addWidget(left_widget)
        
        # 右侧：3D视图
        self.solar_view_3d = GLViewWidget()
        self.solar_view_3d.setBackgroundColor('k')
        display_splitter.addWidget(self.solar_view_3d)
        
        display_splitter.setSizes([self.width() // 2, self.width() // 2])
        solar_layout.addWidget(display_splitter, 1)
        
        # 底部：IMU数据 + 波形图 + STL控制
        bottom_splitter = QSplitter(Qt.Horizontal)

        # 左侧：IMU数据面板（紧凑）
        imu_info_widget = QWidget()
        imu_info_layout = QVBoxLayout(imu_info_widget)
        imu_info_layout.setContentsMargins(4, 4, 4, 4)

        self.imu_info_label = QLabel("IMU 数据")
        self.imu_info_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        imu_info_layout.addWidget(self.imu_info_label)

        self.accel_label = QLabel("Accel: x=0.0, y=0.0, z=0.0")
        self.accel_label.setStyleSheet("color: red; font-size: 11px;")
        imu_info_layout.addWidget(self.accel_label)

        self.gyro_label = QLabel("Gyro: x=0.0, y=0.0, z=0.0")
        self.gyro_label.setStyleSheet("color: green; font-size: 11px;")
        imu_info_layout.addWidget(self.gyro_label)

        self.euler_label = QLabel("Euler: pitch=0.0°, roll=0.0°, yaw=0.0°")
        self.euler_label.setStyleSheet("color: blue; font-size: 11px;")
        imu_info_layout.addWidget(self.euler_label)

        imu_info_layout.addStretch()
        bottom_splitter.addWidget(imu_info_widget)

        # 中间：X/Y/Z 位置波形图
        waveform_group = QGroupBox("光伏板位置波形 (X/Y/Z)")
        waveform_layout = QVBoxLayout(waveform_group)
        waveform_layout.setContentsMargins(2, 2, 2, 2)
        self.waveform_plot = pg.PlotWidget()
        self.waveform_plot.setBackground('k')
        self.waveform_plot.showGrid(x=True, y=True, alpha=0.3)
        self.waveform_plot.setLabel('left', '位置', units='m')
        self.waveform_plot.setLabel('bottom', '采样点')
        self.waveform_plot.addLegend(offset=(0, 0))
        self.waveform_curve_x = self.waveform_plot.plot(pen='r', name='X')
        self.waveform_curve_y = self.waveform_plot.plot(pen='g', name='Y')
        self.waveform_curve_z = self.waveform_plot.plot(pen='b', name='Z')
        waveform_layout.addWidget(self.waveform_plot)
        bottom_splitter.addWidget(waveform_group)

        # 右侧：STL模型控制面板（紧凑）
        stl_group = QGroupBox("STL模型控制")
        stl_layout = QVBoxLayout(stl_group)
        stl_layout.setContentsMargins(4, 4, 4, 4)
        stl_layout.setSpacing(4)

        # 文件行
        file_row = QHBoxLayout()
        self.stl_file_label = QLabel("无模型")
        self.stl_file_label.setStyleSheet("font-size: 10px;")
        file_row.addWidget(self.stl_file_label)
        self.load_stl_btn = QPushButton("加载STL")
        self.load_stl_btn.setFixedHeight(22)
        self.load_stl_btn.clicked.connect(self.load_stl_file)
        file_row.addWidget(self.load_stl_btn)
        stl_layout.addLayout(file_row)

        # 平移控制（紧凑：每行 [标签] [滑块] [微调框]）
        trans_label = QLabel("平移 (m)")
        trans_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        stl_layout.addWidget(trans_label)
        self.trans_sliders = []
        self.trans_spinboxes = []
        for i, axis in enumerate(['X', 'Y', 'Z']):
            row = QHBoxLayout()
            row.setSpacing(2)
            lbl = QLabel(axis)
            lbl.setFixedWidth(12)
            lbl.setStyleSheet("font-size: 10px;")
            row.addWidget(lbl)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.setValue(0)
            row.addWidget(slider)
            spinbox = QDoubleSpinBox()
            spinbox.setRange(-10.0, 10.0)
            spinbox.setSingleStep(0.1)
            spinbox.setValue(0.0)
            spinbox.setDecimals(2)
            spinbox.setFixedWidth(60)
            spinbox.setStyleSheet("font-size: 10px;")
            slider.valueChanged.connect(lambda val, idx=i: self.on_trans_slider_changed(idx, val))
            spinbox.valueChanged.connect(lambda val, idx=i: self.on_trans_spinbox_changed(idx, val))
            row.addWidget(spinbox)
            stl_layout.addLayout(row)
            self.trans_sliders.append(slider)
            self.trans_spinboxes.append(spinbox)

        # 旋转控制（紧凑）
        rot_label = QLabel("旋转 (°)")
        rot_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        stl_layout.addWidget(rot_label)
        self.rot_sliders = []
        self.rot_spinboxes = []
        rot_names = ['P', 'R', 'Y']  # Pitch, Roll, Yaw
        for i, axis in enumerate(rot_names):
            row = QHBoxLayout()
            row.setSpacing(2)
            lbl = QLabel(axis)
            lbl.setFixedWidth(12)
            lbl.setStyleSheet("font-size: 10px;")
            row.addWidget(lbl)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-180, 180)
            slider.setValue(0)
            row.addWidget(slider)
            spinbox = QDoubleSpinBox()
            spinbox.setRange(-180.0, 180.0)
            spinbox.setSingleStep(1.0)
            spinbox.setValue(0.0)
            spinbox.setDecimals(1)
            spinbox.setFixedWidth(50)
            spinbox.setStyleSheet("font-size: 10px;")
            slider.valueChanged.connect(lambda val, idx=i: self.on_rot_slider_changed(idx, val))
            spinbox.valueChanged.connect(lambda val, idx=i: self.on_rot_spinbox_changed(idx, val))
            row.addWidget(spinbox)
            stl_layout.addLayout(row)
            self.rot_sliders.append(slider)
            self.rot_spinboxes.append(spinbox)

        # 缩放控制（紧凑）
        scale_row = QHBoxLayout()
        scale_row.setSpacing(4)
        scale_lbl = QLabel("缩放")
        scale_lbl.setStyleSheet("font-size: 10px; font-weight: bold;")
        scale_row.addWidget(scale_lbl)
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(1, 500)
        self.scale_slider.setValue(100)
        scale_row.addWidget(self.scale_slider)
        self.scale_spinbox = QDoubleSpinBox()
        self.scale_spinbox.setRange(0.01, 5.0)
        self.scale_spinbox.setSingleStep(0.01)
        self.scale_spinbox.setValue(1.0)
        self.scale_spinbox.setDecimals(3)
        self.scale_spinbox.setFixedWidth(60)
        self.scale_spinbox.setStyleSheet("font-size: 10px;")
        self.scale_slider.valueChanged.connect(self.on_scale_slider_changed)
        self.scale_spinbox.valueChanged.connect(self.on_scale_spinbox_changed)
        scale_row.addWidget(self.scale_spinbox)
        stl_layout.addLayout(scale_row)

        # 重置按钮
        self.reset_btn = QPushButton("重置调整")
        self.reset_btn.setFixedHeight(22)
        self.reset_btn.clicked.connect(self.reset_stl_adjustments)
        stl_layout.addWidget(self.reset_btn)

        bottom_splitter.addWidget(stl_group)

        bottom_splitter.setSizes([180, 500, 300])
        solar_layout.addWidget(bottom_splitter, 1)
        
        # 标签页2：IMU姿态
        imu_tab = QWidget()
        imu_layout = QVBoxLayout(imu_tab)
        
        # 说明标签
        info_label = QLabel("IMU姿态显示（STL模型已移至光伏板检测标签页）")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet("font-size: 16px; color: gray; padding: 10px;")
        imu_layout.addWidget(info_label)
        
        # IMU 3D视图
        self.imu_view_3d = GLViewWidget()
        self.imu_view_3d.setBackgroundColor((1.0, 1.0, 1.0, 1.0))
        imu_layout.addWidget(self.imu_view_3d, 1)
        
        # 添加标签页
        tab_widget.addTab(solar_tab, "光伏板位姿估计")
        tab_widget.addTab(imu_tab, "IMU姿态显示")
        
        main_layout.addWidget(tab_widget, 1)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

    def setup_3d_views(self):
        """设置两个3D视图"""
        # 设置光伏板3D视图
        self.setup_solar_3d_view()
        
        # 设置IMU 3D视图
        self.setup_imu_3d_view()

    def setup_solar_3d_view(self):
        """设置光伏板3D视图"""
        self.solar_view_3d.setCameraPosition(distance=1.0, elevation=20, azimuth=45)
        
        # 添加动态海洋背景
        ocean = gl.GLSurfacePlotItem(x=np.linspace(-10,10,50),
                                   y=np.linspace(-10,10,50),
                                   z=np.random.normal(size=(50,50))*0.1,
                                   shader='shaded',
                                   color=(0.1, 0.3, 0.8, 0.6))
        ocean.translate(0, 0, -2)
        self.solar_view_3d.addItem(ocean)
        
        # 添加波浪动画
        self.ocean = ocean
        self.wave_phase = 0
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_waves)
        self.timer.start(50)
        
        world_grid = gl.GLGridItem()
        world_grid.scale(0.5, 0.5, 0.5)
        self.solar_view_3d.addItem(world_grid)
        
        world_axes = CustomAxisItem(size=0.3, width=3, add_arrows=True)
        self.solar_view_3d.addItem(world_axes)
        
        # 创建9个光伏板模型 (3x3网格)
        l, w, h = self.estimator.panel_length, self.estimator.panel_width, self.estimator.panel_height
        grid_rows, grid_cols = self.grid_rows, self.grid_cols
        spacing_x = l * 0.3  # 板间间距（增大到30%）
        spacing_y = w * 0.3
        total_width = grid_cols * l + (grid_cols - 1) * spacing_x
        total_height = grid_rows * w + (grid_rows - 1) * spacing_y
        start_x = -total_width / 2 + l / 2
        start_y = -total_height / 2 + w / 2
        
        self.panel_offsets.clear()
        self.panel_models.clear()
        self.panel_cells.clear()
        
        # 创建每个光伏板
        for gr in range(grid_rows):
            for gc in range(grid_cols):
                # 跳过最中间的光伏板，只保留周围一圈
                if gr == 1 and gc == 1:
                    continue
                offset_x = start_x + gc * (l + spacing_x)
                offset_y = start_y + gr * (w + spacing_y)
                offset_z = 0.0
                self.panel_offsets.append((offset_x, offset_y, offset_z))
                
                # 初始化该板的波浪姿态参数
                wave_params = {
                    'phase_offset': random.uniform(0, 2 * np.pi),  # 相位偏移
                    'pitch_amplitude': random.uniform(-0.2, 0.2),  # 俯仰幅度（弧度）增大
                    'roll_amplitude': random.uniform(-0.2, 0.2),   # 滚转幅度增大
                    'pitch_speed': random.uniform(1.5, 4.0),       # 俯仰速度加快
                    'roll_speed': random.uniform(1.5, 4.0),        # 滚转速度加快
                    'vertical_amplitude': random.uniform(0.05, 0.15), # 垂直幅度增大
                    'vertical_speed': random.uniform(1.5, 4.0),    # 垂直速度加快
                    'time_offset': random.uniform(0, 10.0)         # 时间偏移
                }
                self.panel_wave_params.append(wave_params)
                
                # 板模型顶点 (相对于板中心)
                verts = np.array([[0,0,0],[l,0,0],[l,w,0],[0,w,0],
                                 [0,0,h],[l,0,h],[l,w,h],[0,w,h]]) - np.array([l/2,w/2,h/2])
                faces = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],
                                 [0,1,5],[0,5,4],[2,3,7],[2,7,6],
                                 [1,2,6],[1,6,5],[0,3,7],[0,7,4]])
                colors = np.array([[0.9,0.9,0.9,1]]*4 + [[1,1,1,1]]*4)
                mesh_data = gl.MeshData(vertexes=verts, faces=faces, vertexColors=colors)
                panel_model = gl.GLMeshItem(meshdata=mesh_data, smooth=True,
                                            drawEdges=True, edgeColor=(1,1,1,0.3))
                panel_model.translate(offset_x, offset_y, offset_z)
                self.solar_view_3d.addItem(panel_model)
                self.panel_models.append(panel_model)
                
                # 为该板创建黑色小矩形 (4x9)
                cell_rows, cell_cols = 4, 9
                margin_x, margin_y = l * 0.05, w * 0.05
                cell_area_l, cell_area_w = l - 2 * margin_x, w - 2 * margin_y
                gap_x, gap_y = cell_area_l * 0.02 / cell_cols, cell_area_w * 0.02 / cell_rows
                cell_l, cell_w = (cell_area_l - (cell_cols - 1) * gap_x) / cell_cols, (cell_area_w - (cell_rows - 1) * gap_y) / cell_rows
                
                cell_start_x = -l/2 + margin_x
                cell_start_y = -w/2 + margin_y
                cell_z = h / 2 + 0.001
                
                for r in range(cell_rows):
                    for c in range(cell_cols):
                        x0 = cell_start_x + c * (cell_l + gap_x)
                        y0 = cell_start_y + r * (cell_w + gap_y)
                        cell_verts = np.array([
                            [x0, y0, cell_z],
                            [x0 + cell_l, y0, cell_z],
                            [x0 + cell_l, y0 + cell_w, cell_z],
                            [x0, y0 + cell_w, cell_z]
                        ])
                        cell_faces = np.array([[0, 1, 2], [0, 2, 3]])
                        cell_colors = np.array([[0.05, 0.05, 0.1, 1]] * 4)
                        cell_mesh_data = gl.MeshData(vertexes=cell_verts, faces=cell_faces, vertexColors=cell_colors)
                        cell_item = gl.GLMeshItem(meshdata=cell_mesh_data, smooth=False)
                        cell_item.translate(offset_x, offset_y, offset_z)
                        self.panel_cells.append(cell_item)
                        self.solar_view_3d.addItem(cell_item)
        
        # 添加坐标轴（仅一个，位于网格中心）
        self.panel_axes = CustomAxisItem(size=0.25, width=5, add_arrows=True)
        self.solar_view_3d.addItem(self.panel_axes)

        # 加载STL模型（相机模型）
        try:
            stl_mesh = mesh.Mesh.from_file(STL_MODEL_PATH)
            vertices = stl_mesh.vectors.reshape(-1, 3)
            faces = np.arange(len(vertices)).reshape(-1, 3)
            
            center = np.mean(vertices, axis=0)
            vertices -= center
            
            self.camera_model = gl.GLMeshItem(
                vertexes=vertices,
                faces=faces,
                smooth=True,
                color=(0.2, 0.5, 0.8, 1.0),
                shader='shaded'
            )
            self.camera_model.scale(0.05, 0.05, 0.05)
            self.solar_view_3d.addItem(self.camera_model)
            print(f"✅ 成功加载STL模型: {STL_MODEL_PATH}")
        except Exception as e:
            print(f"❌ 加载STL模型失败: {e}")
            # 使用默认立方体
            self.camera_model = gl.GLBoxItem()
            self.camera_model.setSize(1.5, 0.8, 0.25)
            self.camera_model.setColor((0.2, 0.5, 0.8, 1.0))
            self.solar_view_3d.addItem(self.camera_model)

    def setup_imu_3d_view(self):
        """设置IMU 3D视图"""
        self.imu_view_3d.setCameraPosition(distance=15, elevation=30, azimuth=45)
        
        # 坐标系网格
        grid = gl.GLGridItem()
        grid.setSize(10, 10, 2)
        grid.setColor((0.5, 0.5, 0.5, 1.0))
        self.imu_view_3d.addItem(grid)
        
        # 全局坐标系
        self.global_axis = gl.GLAxisItem()
        self.global_axis.setSize(3, 3, 3)
        self.imu_view_3d.addItem(self.global_axis)
        
        # 创建一个简单的立方体作为IMU姿态指示器
        self.imu_indicator = gl.GLBoxItem()
        self.imu_indicator.setSize(2.0, 1.0, 0.5)
        self.imu_indicator.setColor((0.8, 0.2, 0.2, 1.0))  # 红色
        self.imu_view_3d.addItem(self.imu_indicator)
        
        # 注意：STL模型（self.camera_model）现在位于光伏板3D视图中
        # 因此这里不加载STL模型

    def calibrate_camera(self):
        if self.estimator.calibrate_camera('st', chessboard_size=(8, 5), square_size=0.025):
            self.calibrated = True
            self.status_bar.showMessage("相机标定成功")
        else:
            self.status_bar.showMessage("相机标定失败，请检查标定图片")

    def load_model(self):
        if self.estimator.load_corner_model(r'C:\Users\a1815\Downloads\c.v2i.yolov8\best.pt'):
            self.status_bar.showMessage("模型加载成功")
        else:
            self.status_bar.showMessage("模型加载失败")

    def toggle_detection(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.start_btn.setText("开始检测")
            self.status_bar.showMessage("检测已停止")
        else:
            if not self.calibrated:
                self.status_bar.showMessage("请先进行相机标定")
                return
            if self.estimator.corner_model is None:
                self.status_bar.showMessage("请先加载角点检测模型")
                return
                
            source = 0
            if self.source_combo.currentText() == "视频文件":
                path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov)")
                if not path:
                    return
                source = path
                
            self.video_thread = VideoThread(self.estimator)
            self.video_thread.set_video_source(source)
            self.video_thread.frame_processed.connect(self.update_frame)
            self.video_thread.start()
            self.start_btn.setText("停止检测")
            self.status_bar.showMessage("检测中...")

    def toggle_imu(self):
        if self.imu_thread and self.imu_thread.isRunning():
            self.imu_thread.stop()
            self.imu_btn.setText("启动IMU")
            self.status_bar.showMessage("IMU已停止")
        else:
            self.imu_thread = IMUThread()
            self.imu_thread.imu_data_updated.connect(self.update_imu_data)
            self.imu_thread.start()
            self.imu_btn.setText("停止IMU")
            self.status_bar.showMessage("IMU已启动")

    def update_frame(self, frame, params):
        h, w, ch = frame.shape
        q_img = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), 
                                                Qt.KeepAspectRatio, 
                                                Qt.SmoothTransformation))
        
        if params and 'rotation_matrix' in params:
            pose_text = (f"位置 (m):  X={params['position'][0]:.3f}, Y={params['position'][1]:.3f}, Z={params['position'][2]:.3f}\n"
                        f"距离: {params['distance']:.2f}m\n"
                        f"俯仰角 (Pitch): {params['pitch_angle']:.1f}°\n"
                        f"偏航角 (Yaw):   {params['yaw_angle']:.1f}°\n"
                        f"滚转角 (Roll):  {params['roll_angle']:.1f}°")
            self.pose_label.setText(pose_text)
            self.update_solar_3d_model_pose(params['rotation_matrix'], params['tvec'])
            # 更新位置波形图
            x, y, z = params['position']
            self.position_history['x'].append(x)
            self.position_history['y'].append(y)
            self.position_history['z'].append(z)
            if len(self.position_history['x']) > self.max_history:
                self.position_history['x'] = self.position_history['x'][-self.max_history:]
                self.position_history['y'] = self.position_history['y'][-self.max_history:]
                self.position_history['z'] = self.position_history['z'][-self.max_history:]
            self.update_waveform_plot()
        else:
            self.pose_label.setText("未检测到目标或位姿估计失败")
            for panel in self.panel_models:
                panel.setTransform(Transform3D())
            if self.panel_axes:
                self.panel_axes.setTransform(Transform3D())
            for cell in self.panel_cells:
                cell.setTransform(Transform3D())

    def update_imu_data(self, imu_data):
        """更新IMU数据显示"""
        # 更新标签
        self.accel_label.setText(f"Accel: x={imu_data['accel']['x']:.3f}, "
                                 f"y={imu_data['accel']['y']:.3f}, "
                                 f"z={imu_data['accel']['z']:.3f}")
        self.gyro_label.setText(f"Gyro: x={imu_data['gyro']['x']:.3f}, "
                                f"y={imu_data['gyro']['y']:.3f}, "
                                f"z={imu_data['gyro']['z']:.3f}")
        self.euler_label.setText(f"Euler: pitch={imu_data['euler']['pitch']:.1f}°, "
                                 f"roll={imu_data['euler']['roll']:.1f}°, "
                                 f"yaw={imu_data['euler']['yaw']:.1f}°")
        
        # 更新3D模型
        self.update_imu_3d_model_pose(imu_data['rotation_matrix'])

    def update_solar_3d_model_pose(self, rmat, tvec=None):
        """更新光伏板3D模型姿态，包含平移（如果提供），并存储检测变换矩阵"""
        if not self.panel_models or self.panel_axes is None:
            return
            
        # 构建4x4变换矩阵
        transform = np.eye(4)
        transform[:3, :3] = rmat
        if tvec is not None:
            # tvec 是相机坐标系下的平移向量，直接放入第四列
            transform[:3, 3] = tvec.flatten()
        
        # 从OpenCV坐标系转换到OpenGL坐标系
        cv_to_gl = np.array([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
        gl_transform = cv_to_gl @ transform
        # 存储检测变换矩阵
        self.detection_transform_matrix = gl_transform
        
        # 为每个板计算波浪变换并应用组合变换
        for idx, panel in enumerate(self.panel_models):
            if idx >= len(self.panel_wave_params):
                continue
            params = self.panel_wave_params[idx]
            t = time.time() + params['time_offset']
            
            # 计算俯仰和滚转角度（正弦波动）
            pitch = params['pitch_amplitude'] * np.sin(params['pitch_speed'] * t + params['phase_offset'])
            roll = params['roll_amplitude'] * np.sin(params['roll_speed'] * t + params['phase_offset'])
            # 计算垂直位移
            vertical = params['vertical_amplitude'] * np.sin(params['vertical_speed'] * t + params['phase_offset'])
            # 调试：打印第一个板的波浪参数
            if idx == 0:
                print(f"波浪更新: pitch={pitch:.3f}, roll={roll:.3f}, vertical={vertical:.3f}")
            
            # 构建波浪变换矩阵（局部变换）
            wave_matrix = np.eye(4)
            cp, sp = np.cos(pitch), np.sin(pitch)
            cr, sr = np.cos(roll), np.sin(roll)
            Rx = np.array([[1, 0, 0, 0],
                           [0, cr, -sr, 0],
                           [0, sr, cr, 0],
                           [0, 0, 0, 1]])
            Ry = np.array([[cp, 0, sp, 0],
                           [0, 1, 0, 0],
                           [-sp, 0, cp, 0],
                           [0, 0, 0, 1]])
            rotation_matrix = Ry @ Rx
            wave_matrix = rotation_matrix.copy()
            wave_matrix[2, 3] = vertical
            
            # 获取该板的偏移量
            offset_x, offset_y, offset_z = self.panel_offsets[idx]
            offset_matrix = np.eye(4)
            offset_matrix[0, 3] = offset_x
            offset_matrix[1, 3] = offset_y
            offset_matrix[2, 3] = offset_z
            
            # 组合变换：先应用偏移量，再应用波浪变换，最后应用检测到的姿态变换
            # 即 combined = detection_matrix @ wave_matrix @ offset_matrix
            combined_matrix = self.detection_transform_matrix @ wave_matrix @ offset_matrix
            combined_transform = Transform3D(combined_matrix)
            
            # 应用变换到光伏板模型
            panel.setTransform(combined_transform)
            
            # 更新该板对应的小矩形
            cells_per_panel = 4 * 9
            start_idx = idx * cells_per_panel
            end_idx = start_idx + cells_per_panel
            if start_idx < len(self.panel_cells):
                for cell_idx in range(start_idx, min(end_idx, len(self.panel_cells))):
                    self.panel_cells[cell_idx].setTransform(combined_transform)
        
        # 更新坐标轴（使用第一个板的变换）
        if self.panel_axes:
            if self.panel_models:
                self.panel_axes.setTransform(self.panel_models[0].transform())
            else:
                self.panel_axes.setTransform(Transform3D(self.detection_transform_matrix))

    def update_imu_3d_model_pose(self, rmat):
        """更新IMU 3D模型姿态"""
        # 存储最新的IMU旋转矩阵
        self.last_imu_rotation_matrix = rmat
        # 更新STL模型姿态（结合手动调整）
        self.update_stl_model_pose()
        
        # 更新IMU 3D视图中的指示器（仅IMU旋转，不含手动调整）
        if hasattr(self, 'imu_indicator') and self.imu_indicator is not None:
            # 创建旋转矩阵
            imu_matrix = np.eye(4)
            imu_matrix[:3, :3] = rmat
            # 转换为Transform3D
            transform = Transform3D(imu_matrix)
            self.imu_indicator.setTransform(transform)
    
    def update_stl_model_pose(self):
        """更新STL模型姿态，结合IMU旋转和手动调整"""
        if self.camera_model is None:
            return

        # 如果没有IMU数据，使用单位矩阵
        if self.last_imu_rotation_matrix is None:
            imu_matrix = np.eye(4)
        else:
            imu_matrix = np.eye(4)
            imu_matrix[:3, :3] = self.last_imu_rotation_matrix

        # 手动调整矩阵
        manual_matrix = self.stl_manual_transform

        # 总变换：先应用手动调整，再应用IMU旋转（全局姿态）
        # 即 T_total = imu_matrix @ manual_matrix
        total_matrix = imu_matrix @ manual_matrix

        # 转换为Transform3D并应用
        transform = Transform3D(total_matrix)
        self.camera_model.setTransform(transform)

    def update_waveform_plot(self):
        """更新位置波形图"""
        xs = self.position_history['x']
        if len(xs) < 2:
            return
        n = len(xs)
        t = list(range(n))
        self.waveform_curve_x.setData(t, self.position_history['x'])
        self.waveform_curve_y.setData(t, self.position_history['y'])
        self.waveform_curve_z.setData(t, self.position_history['z'])
    
    def load_stl_file(self):
        """加载STL文件并更新3D模型（添加到光伏板3D视图）"""
        path, _ = QFileDialog.getOpenFileName(self, "选择STL文件", "", "STL文件 (*.stl)")
        if not path:
            return
        
        try:
            stl_mesh = mesh.Mesh.from_file(path)
            vertices = stl_mesh.vectors.reshape(-1, 3)
            faces = np.arange(len(vertices)).reshape(-1, 3)
            
            center = np.mean(vertices, axis=0)
            vertices -= center
            
            # 移除旧的模型（从光伏板3D视图中移除）
            if self.camera_model is not None:
                self.solar_view_3d.removeItem(self.camera_model)
            
            self.camera_model = gl.GLMeshItem(
                vertexes=vertices,
                faces=faces,
                smooth=True,
                color=(0.2, 0.5, 0.8, 1.0),
                shader='shaded'
            )
            # 应用当前的手动调整参数
            self.apply_stl_adjustments()
            self.solar_view_3d.addItem(self.camera_model)
            
            self.stl_file_label.setText(f"当前模型: {os.path.basename(path)}")
            self.status_bar.showMessage(f"STL模型加载成功: {path}")
            print(f"✅ 成功加载STL模型: {path}")
        except Exception as e:
            self.status_bar.showMessage(f"加载STL模型失败: {e}")
            print(f"❌ 加载STL模型失败: {e}")

    def on_trans_slider_changed(self, idx, val):
        """平移滑块改变"""
        # 滑块范围 -100 到 100，映射到 -10.0 到 10.0
        value = val / 10.0
        self.trans_spinboxes[idx].setValue(value)
        self.stl_translation[idx] = value
        self.apply_stl_adjustments()

    def on_trans_spinbox_changed(self, idx, val):
        """平移微调框改变"""
        # 微调框值直接使用
        slider_val = int(val * 10)
        self.trans_sliders[idx].setValue(slider_val)
        self.stl_translation[idx] = val
        self.apply_stl_adjustments()

    def on_rot_slider_changed(self, idx, val):
        """旋转滑块改变"""
        self.rot_spinboxes[idx].setValue(val)
        self.stl_rotation[idx] = val
        self.apply_stl_adjustments()

    def on_rot_spinbox_changed(self, idx, val):
        """旋转微调框改变"""
        self.rot_sliders[idx].setValue(int(val))
        self.stl_rotation[idx] = val
        self.apply_stl_adjustments()

    def on_scale_slider_changed(self, val):
        """缩放滑块改变"""
        # 滑块范围 1-500 映射到 0.01-5.0
        scale = val / 100.0
        self.scale_spinbox.setValue(scale)
        self.stl_scale = scale
        self.apply_stl_adjustments()

    def on_scale_spinbox_changed(self, val):
        """缩放微调框改变"""
        slider_val = int(val * 100)
        self.scale_slider.setValue(slider_val)
        self.stl_scale = val
        self.apply_stl_adjustments()

    def apply_stl_adjustments(self):
        """计算手动调整矩阵并更新STL模型姿态"""
        if self.camera_model is None:
            return
        
        # 创建平移矩阵
        tx, ty, tz = self.stl_translation
        translation_matrix = np.eye(4)
        translation_matrix[0, 3] = tx
        translation_matrix[1, 3] = ty
        translation_matrix[2, 3] = tz
        
        # 创建旋转矩阵 (欧拉角 ZYX 顺序)
        pitch, roll, yaw = np.radians(self.stl_rotation)
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0, 0],
                       [np.sin(yaw),  np.cos(yaw), 0, 0],
                       [0,            0,           1, 0],
                       [0,            0,           0, 1]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch), 0],
                       [0,             1, 0,             0],
                       [-np.sin(pitch),0, np.cos(pitch), 0],
                       [0,             0, 0,             1]])
        Rx = np.array([[1, 0,              0, 0],
                       [0, np.cos(roll), -np.sin(roll), 0],
                       [0, np.sin(roll),  np.cos(roll), 0],
                       [0, 0,              0,           1]])
        rotation_matrix = Rz @ Ry @ Rx
        
        # 创建缩放矩阵
        scale_matrix = np.eye(4)
        scale_matrix[0, 0] = self.stl_scale
        scale_matrix[1, 1] = self.stl_scale
        scale_matrix[2, 2] = self.stl_scale
        
        # 组合变换：先缩放，再旋转，再平移
        transform = translation_matrix @ rotation_matrix @ scale_matrix
        self.stl_manual_transform = transform
        
        # 更新模型姿态（结合IMU旋转）
        self.update_stl_model_pose()

    def reset_stl_adjustments(self):
        """重置所有调整参数"""
        self.stl_translation = [0.0, 0.0, 0.0]
        self.stl_rotation = [0.0, 0.0, 0.0]
        self.stl_scale = 1.0
        
        # 更新UI控件
        for i in range(3):
            self.trans_sliders[i].setValue(0)
            self.trans_spinboxes[i].setValue(0.0)
            self.rot_sliders[i].setValue(0)
            self.rot_spinboxes[i].setValue(0.0)
        self.scale_slider.setValue(100)
        self.scale_spinbox.setValue(1.0)
        
        # 应用重置
        self.apply_stl_adjustments()
        self.status_bar.showMessage("STL模型调整已重置")

    def update_waves(self):
        """更新海洋波浪动画，为每个光伏板计算独立的波浪姿态"""
        print("波浪更新定时器触发")
        # 更新海洋表面
        x = np.linspace(-10, 10, 50)
        y = np.linspace(-10, 10, 50)
        xv, yv = np.meshgrid(x, y)
        self.wave_phase += 0.1
        z = 0.1 * (np.sin(np.sqrt(xv**2 + yv**2) - self.wave_phase) +
                  np.sin(0.8*xv + self.wave_phase*0.7) +
                  np.sin(0.8*yv + self.wave_phase*0.3))
        self.ocean.setData(z=z)
        
        # 如果没有检测到的姿态变换，使用单位矩阵
        if not hasattr(self, 'detection_transform_matrix') or self.detection_transform_matrix is None:
            detection_matrix = np.eye(4)
        else:
            detection_matrix = self.detection_transform_matrix
        
        # 为每个板计算波浪变换并应用组合变换
        for idx, panel in enumerate(self.panel_models):
            if idx >= len(self.panel_wave_params):
                continue
            params = self.panel_wave_params[idx]
            t = time.time() + params['time_offset']
            
            # 计算俯仰和滚转角度（正弦波动）
            pitch = params['pitch_amplitude'] * np.sin(params['pitch_speed'] * t + params['phase_offset'])
            roll = params['roll_amplitude'] * np.sin(params['roll_speed'] * t + params['phase_offset'])
            # 计算垂直位移
            vertical = params['vertical_amplitude'] * np.sin(params['vertical_speed'] * t + params['phase_offset'])
            if idx == 0:
                print(f"波浪参数: pitch={pitch:.3f}, roll={roll:.3f}, vertical={vertical:.3f}")
            
            # 构建波浪变换矩阵（局部变换）
            wave_matrix = np.eye(4)
            # 旋转（俯仰、滚转）
            cp, sp = np.cos(pitch), np.sin(pitch)
            cr, sr = np.cos(roll), np.sin(roll)
            # 绕X轴旋转（滚转），绕Y轴旋转（俯仰）
            Rx = np.array([[1, 0, 0, 0],
                           [0, cr, -sr, 0],
                           [0, sr, cr, 0],
                           [0, 0, 0, 1]])
            Ry = np.array([[cp, 0, sp, 0],
                           [0, 1, 0, 0],
                           [-sp, 0, cp, 0],
                           [0, 0, 0, 1]])
            # 组合旋转：先滚转再俯仰（顺序可调）
            rotation_matrix = Ry @ Rx
            wave_matrix = rotation_matrix.copy()
            wave_matrix[2, 3] = vertical
            
            # 获取该板的偏移量
            offset_x, offset_y, offset_z = self.panel_offsets[idx]
            offset_matrix = np.eye(4)
            offset_matrix[0, 3] = offset_x
            offset_matrix[1, 3] = offset_y
            offset_matrix[2, 3] = offset_z
            
            # 组合变换：先应用偏移量，再应用波浪变换，最后应用检测到的姿态变换
            # 即 combined = detection_matrix @ wave_matrix @ offset_matrix
            combined_matrix = detection_matrix @ wave_matrix @ offset_matrix
            combined_transform = Transform3D(combined_matrix)
            
            # 应用变换到光伏板模型
            panel.setTransform(combined_transform)
            
            # 更新该板对应的小矩形
            # 每个板有 4*9 = 36 个小矩形，它们在 self.panel_cells 中是按顺序存储的
            # 我们需要找到属于该板的小矩形
            # 由于创建顺序是：对于每个板，依次创建所有小矩形并追加到 panel_cells
            # 因此我们可以通过索引计算
            cells_per_panel = 4 * 9  # 每个板36个小矩形
            start_idx = idx * cells_per_panel
            end_idx = start_idx + cells_per_panel
            if start_idx < len(self.panel_cells):
                for cell_idx in range(start_idx, min(end_idx, len(self.panel_cells))):
                    self.panel_cells[cell_idx].setTransform(combined_transform)
        
        # 更新坐标轴（使用第一个板的变换，或使用检测变换）
        if self.panel_axes:
            if self.panel_models:
                self.panel_axes.setTransform(self.panel_models[0].transform())
            else:
                self.panel_axes.setTransform(Transform3D(detection_matrix))

    def closeEvent(self, event):
        """关闭事件处理"""
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
        if self.imu_thread and self.imu_thread.isRunning():
            self.imu_thread.stop()
        if hasattr(self, 'timer'):
            self.timer.stop()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = SolarPanelPoseApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()