"""
光伏板位姿估计系统 - Qt5界面
支持摄像头和视频文件的实时位姿估计,并提供3D可视化
新增功能：
- 导入STL文件模型（需安装numpy-stl）
- 手动调整模型位置（平移/旋转）类似VOFA+
- 实时调整滑块和微调框控制
"""

import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QWidget, QComboBox,
                             QGroupBox, QStatusBar, QSplitter, QSlider, QDoubleSpinBox, QFormLayout)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap
from solar_panel_pose_estimation import SolarPanelPoseEstimator
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import GLViewWidget
from pyqtgraph.Transform3D import Transform3D
try:
    from stl import mesh
    STL_AVAILABLE = True
except ImportError:
    STL_AVAILABLE = False
    print("警告: 未安装 numpy-stl，STL导入功能不可用。请运行 'pip install numpy-stl'")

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
    def set_video_source(self, source): self.video_source = source
    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            print(f"无法打开视频源: {self.video_source}")
            return
        while self.running:
            ret, frame = self.cap.read()
            if not ret: break
            corners = self.estimator.detect_corners(frame)
            if corners is None:
                self.frame_processed.emit(frame, {})
                continue
            rotation_matrix, tvec = self.estimator.estimate_pose(corners)
            if rotation_matrix is None:
                self.frame_processed.emit(frame, {})
                continue
            params = self.estimator.calculate_pose_parameters(rotation_matrix, tvec)
            params['rotation_matrix'] = rotation_matrix
            params['tvec'] = tvec
            result_frame, _ = self.estimator.visualize_results(frame.copy(), corners, rotation_matrix, tvec)
            self.frame_processed.emit(result_frame, params)
        self.cap.release()
    def stop(self):
        self.running = False
        self.wait()

class SolarPanelPoseApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("光伏板位姿估计与3D可视化系统")
        self.setGeometry(100, 100, 1600, 900)
        self.estimator = SolarPanelPoseEstimator(panel_length=0.35, panel_width=0.24, panel_height=0.015)
        self.calibrated = False
        self.video_thread = None
        self.panel_model = None
        self.panel_axes = None
        self.panel_cells = []
        # STL模型相关
        self.stl_model_item = None
        self.stl_vertices = None
        self.stl_faces = None
        self.stl_transform = Transform3D()  # 初始单位矩阵（总变换）
        self.stl_manual_transform = Transform3D()  # 手动变换
        self.stl_wave_transform = Transform3D()  # 波浪变换
        self.stl_scale = 1.0  # 缩放因子
        self.stl_available = STL_AVAILABLE
        self.stl_axes = None  # STL坐标轴
        self.wave_phase_stl = 0.0  # STL波浪相位
        self.init_ui()
        self.setup_3d_view()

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
        self.load_model_btn = QPushButton("加载模型")
        self.load_model_btn.clicked.connect(self.load_model)
        control_layout.addWidget(self.load_model_btn)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["摄像头", "视频文件"])
        control_layout.addWidget(self.source_combo)
        self.start_btn = QPushButton("开始检测")
        self.start_btn.clicked.connect(self.toggle_detection)
        control_layout.addWidget(self.start_btn)
        main_layout.addWidget(control_group)

        # 主水平分割器：左侧25%，右侧75%
        main_splitter = QSplitter(Qt.Horizontal)
        
        # 左侧部件（25%宽度）
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        # 视频标签
        self.video_label = QLabel("视频流将显示在这里")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(240, 180)
        self.video_label.setStyleSheet("border: 1px solid gray; background-color: black;")
        left_layout.addWidget(self.video_label, 3)  # 视频占较多空间
        
        # 位姿标签
        self.pose_label = QLabel("位姿信息将显示在这里")
        self.pose_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.pose_label.setStyleSheet("font-size: 12pt; padding: 5px; border: 1px solid gray;")
        self.pose_label.setFixedHeight(120)
        left_layout.addWidget(self.pose_label, 1)
        
        # STL模型控制组（可折叠）
        stl_group = QGroupBox("STL模型控制")
        stl_group.setCheckable(True)
        stl_group.setChecked(False)  # 默认折叠
        stl_layout = QVBoxLayout(stl_group)
        
        # 按钮行
        button_layout = QHBoxLayout()
        self.import_stl_btn = QPushButton("导入STL")
        self.import_stl_btn.clicked.connect(self.import_stl)
        self.import_stl_btn.setEnabled(self.stl_available)
        button_layout.addWidget(self.import_stl_btn)
        self.reset_stl_btn = QPushButton("重置位置")
        self.reset_stl_btn.clicked.connect(self.reset_stl_position)
        self.reset_stl_btn.setEnabled(False)
        button_layout.addWidget(self.reset_stl_btn)
        self.delete_stl_btn = QPushButton("删除模型")
        self.delete_stl_btn.clicked.connect(self.delete_stl_model)
        self.delete_stl_btn.setEnabled(False)
        button_layout.addWidget(self.delete_stl_btn)
        stl_layout.addLayout(button_layout)

        # 平移控制
        trans_group = QGroupBox("平移")
        trans_layout = QFormLayout(trans_group)
        self.trans_x_slider = QSlider(Qt.Horizontal)
        self.trans_x_slider.setRange(-1000, 1000)
        self.trans_x_slider.setMaximumWidth(200)
        self.trans_x_slider.setValue(0)
        self.trans_x_slider.valueChanged.connect(self.update_stl_transform)
        self.trans_x_spin = QDoubleSpinBox()
        self.trans_x_spin.setMaximumWidth(80)
        self.trans_x_spin.setRange(-10.0, 10.0)
        self.trans_x_spin.setSingleStep(0.01)
        self.trans_x_spin.setValue(0.0)
        self.trans_x_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        trans_layout.addRow("X:", self.trans_x_slider)
        trans_layout.addRow("值:", self.trans_x_spin)

        self.trans_y_slider = QSlider(Qt.Horizontal)
        self.trans_y_slider.setRange(-1000, 1000)
        self.trans_y_slider.setMaximumWidth(200)
        self.trans_y_slider.setValue(0)
        self.trans_y_slider.valueChanged.connect(self.update_stl_transform)
        self.trans_y_spin = QDoubleSpinBox()
        self.trans_y_spin.setMaximumWidth(80)
        self.trans_y_spin.setRange(-10.0, 10.0)
        self.trans_y_spin.setSingleStep(0.01)
        self.trans_y_spin.setValue(0.0)
        self.trans_y_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        trans_layout.addRow("Y:", self.trans_y_slider)
        trans_layout.addRow("值:", self.trans_y_spin)

        self.trans_z_slider = QSlider(Qt.Horizontal)
        self.trans_z_slider.setRange(-1000, 1000)
        self.trans_z_slider.setMaximumWidth(200)
        self.trans_z_slider.setValue(0)
        self.trans_z_slider.valueChanged.connect(self.update_stl_transform)
        self.trans_z_spin = QDoubleSpinBox()
        self.trans_z_spin.setMaximumWidth(80)
        self.trans_z_spin.setRange(-10.0, 10.0)
        self.trans_z_spin.setSingleStep(0.01)
        self.trans_z_spin.setValue(0.0)
        self.trans_z_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        trans_layout.addRow("Z:", self.trans_z_slider)
        trans_layout.addRow("值:", self.trans_z_spin)
        stl_layout.addWidget(trans_group)

        # 旋转控制
        rot_group = QGroupBox("旋转 (度)")
        rot_layout = QFormLayout(rot_group)
        self.rot_x_slider = QSlider(Qt.Horizontal)
        self.rot_x_slider.setRange(-1800, 1800)
        self.rot_x_slider.setMaximumWidth(200)
        self.rot_x_slider.setValue(0)
        self.rot_x_slider.valueChanged.connect(self.update_stl_transform)
        self.rot_x_spin = QDoubleSpinBox()
        self.rot_x_spin.setMaximumWidth(80)
        self.rot_x_spin.setRange(-180.0, 180.0)
        self.rot_x_spin.setSingleStep(0.1)
        self.rot_x_spin.setValue(0.0)
        self.rot_x_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        rot_layout.addRow("绕X:", self.rot_x_slider)
        rot_layout.addRow("值:", self.rot_x_spin)

        self.rot_y_slider = QSlider(Qt.Horizontal)
        self.rot_y_slider.setRange(-1800, 1800)
        self.rot_y_slider.setMaximumWidth(200)
        self.rot_y_slider.setValue(0)
        self.rot_y_slider.valueChanged.connect(self.update_stl_transform)
        self.rot_y_spin = QDoubleSpinBox()
        self.rot_y_spin.setMaximumWidth(80)
        self.rot_y_spin.setRange(-180.0, 180.0)
        self.rot_y_spin.setSingleStep(0.1)
        self.rot_y_spin.setValue(0.0)
        self.rot_y_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        rot_layout.addRow("绕Y:", self.rot_y_slider)
        rot_layout.addRow("值:", self.rot_y_spin)

        self.rot_z_slider = QSlider(Qt.Horizontal)
        self.rot_z_slider.setRange(-1800, 1800)
        self.rot_z_slider.setMaximumWidth(200)
        self.rot_z_slider.setValue(0)
        self.rot_z_slider.valueChanged.connect(self.update_stl_transform)
        self.rot_z_spin = QDoubleSpinBox()
        self.rot_z_spin.setMaximumWidth(80)
        self.rot_z_spin.setRange(-180.0, 180.0)
        self.rot_z_spin.setSingleStep(0.1)
        self.rot_z_spin.setValue(0.0)
        self.rot_z_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        rot_layout.addRow("绕Z:", self.rot_z_slider)
        rot_layout.addRow("值:", self.rot_z_spin)
        stl_layout.addWidget(rot_group)

        # 缩放控制
        scale_group = QGroupBox("缩放")
        scale_layout = QFormLayout(scale_group)
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(10, 500)  # 0.1 到 5.0，步进0.01
        self.scale_slider.setMaximumWidth(200)
        self.scale_slider.setValue(100)  # 对应1.0
        self.scale_slider.valueChanged.connect(self.update_stl_transform)
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setMaximumWidth(80)
        self.scale_spin.setRange(0.1, 5.0)
        self.scale_spin.setSingleStep(0.01)
        self.scale_spin.setValue(1.0)
        self.scale_spin.valueChanged.connect(self.update_stl_transform_from_spin)
        scale_layout.addRow("缩放因子:", self.scale_slider)
        scale_layout.addRow("值:", self.scale_spin)
        stl_layout.addWidget(scale_group)

        self.stl_file_label = QLabel("未加载STL文件")
        stl_layout.addWidget(self.stl_file_label)
        
        left_layout.addWidget(stl_group, 2)  # STL控制占一定比例
        
        main_splitter.addWidget(left_widget)
        
        # 右侧3D视图
        self.view_3d = GLViewWidget()
        self.view_3d.setBackgroundColor('k')
        main_splitter.addWidget(self.view_3d)
        
        # 设置分割比例：左侧25%，右侧75%
        main_splitter.setSizes([int(self.width() * 0.25), int(self.width() * 0.75)])
        main_layout.addWidget(main_splitter, 1)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

    def setup_3d_view(self):
        self.view_3d.setCameraPosition(distance=1.0, elevation=20, azimuth=45)
        
        # 添加动态海洋背景
        ocean = gl.GLSurfacePlotItem(x=np.linspace(-10,10,50),
                                   y=np.linspace(-10,10,50),
                                   z=np.random.normal(size=(50,50))*0.1,
                                   shader='shaded',
                                   color=(0.1, 0.3, 0.8, 0.6))
        ocean.translate(0, 0, -2)
        self.view_3d.addItem(ocean)
        
        # 添加波浪动画
        self.ocean = ocean
        self.wave_phase = 0
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_waves)
        self.timer.start(50)  # 20fps
        
        world_grid = gl.GLGridItem(); world_grid.scale(0.5, 0.5, 0.5); self.view_3d.addItem(world_grid)
        world_axes = CustomAxisItem(size=0.3, width=3, add_arrows=True); self.view_3d.addItem(world_axes)
        l, w, h = self.estimator.panel_length, self.estimator.panel_width, self.estimator.panel_height
        verts = np.array([[0,0,0],[l,0,0],[l,w,0],[0,w,0],[0,0,h],[l,0,h],[l,w,h],[0,w,h]]) - np.array([l/2,w/2,h/2])
        faces = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[0,3,7],[0,7,4]])
        colors = np.array([[0.9,0.9,0.9,1]]*4 + [[1,1,1,1]]*4)  # 白色基座
        mesh_data = gl.MeshData(vertexes=verts, faces=faces, vertexColors=colors)
        self.panel_model = gl.GLMeshItem(meshdata=mesh_data, smooth=True, drawEdges=True, edgeColor=(1,1,1,0.3))
        self.panel_axes = CustomAxisItem(size=0.25, width=5, add_arrows=True)
        self.view_3d.addItem(self.panel_axes)
        self.view_3d.addItem(self.panel_model)

        # 创建光伏板上的黑色小矩形 (4x9)
        rows, cols = 4, 9
        margin_x, margin_y = l * 0.05, w * 0.05
        cell_area_l, cell_area_w = l - 2 * margin_x, w - 2 * margin_y
        gap_x, gap_y = cell_area_l * 0.02 / cols, cell_area_w * 0.02 / rows
        cell_l, cell_w = (cell_area_l - (cols - 1) * gap_x) / cols, (cell_area_w - (rows - 1) * gap_y) / rows
        
        start_x = -l/2 + margin_x
        start_y = -w/2 + margin_y
        cell_z = h / 2 + 0.001  # 略高于蓝色表面以避免Z-fighting

        for r in range(rows):
            for c in range(cols):
                x0 = start_x + c * (cell_l + gap_x)
                y0 = start_y + r * (cell_w + gap_y)
                cell_verts = np.array([
                    [x0, y0, cell_z],
                    [x0 + cell_l, y0, cell_z],
                    [x0 + cell_l, y0 + cell_w, cell_z],
                    [x0, y0 + cell_w, cell_z]
                ])
                cell_faces = np.array([[0, 1, 2], [0, 2, 3]])
                cell_colors = np.array([[0.05, 0.05, 0.1, 1]] * 4) # 深黑色
                cell_mesh_data = gl.MeshData(vertexes=cell_verts, faces=cell_faces, vertexColors=cell_colors)
                cell_item = gl.GLMeshItem(meshdata=cell_mesh_data, smooth=False)
                
                self.panel_cells.append(cell_item)
                self.view_3d.addItem(cell_item)

    def calibrate_camera(self):
        if self.estimator.calibrate_camera('st', chessboard_size=(8, 5), square_size=0.025):
            self.calibrated = True; self.status_bar.showMessage("相机标定成功")
        else: self.status_bar.showMessage("相机标定失败，请检查标定图片")

    def load_model(self):
        if self.estimator.load_corner_model(r'C:\Users\a1815\Downloads\c.v2i.yolov8\best.pt'):
            self.status_bar.showMessage("模型加载成功")
        else: self.status_bar.showMessage("模型加载失败")

    def toggle_detection(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop(); self.start_btn.setText("开始检测"); self.status_bar.showMessage("检测已停止")
        else:
            if not self.calibrated: self.status_bar.showMessage("请先进行相机标定"); return
            if self.estimator.corner_model is None: self.status_bar.showMessage("请先加载角点检测模型"); return
            source = 0
            if self.source_combo.currentText() == "视频文件":
                path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov)")
                if not path: return
                source = path
            self.video_thread = VideoThread(self.estimator); self.video_thread.set_video_source(source); self.video_thread.frame_processed.connect(self.update_frame); self.video_thread.start()
            self.start_btn.setText("停止检测"); self.status_bar.showMessage("检测中...")

    def update_frame(self, frame, params):
        h, w, ch = frame.shape
        q_img = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img); self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if params and 'rotation_matrix' in params:
            pose_text = (f"位置 (m):  X={params['position'][0]:.3f}, Y={params['position'][1]:.3f}, Z={params['position'][2]:.3f}\n"
                         f"距离: {params['distance']:.2f}m\n"
                         f"俯仰角 (Pitch): {params['pitch_angle']:.1f}°\n"
                         f"偏航角 (Yaw):   {params['yaw_angle']:.1f}°\n"
                         f"滚转角 (Roll):  {params['roll_angle']:.1f}°")
            self.pose_label.setText(pose_text)
            self.update_3d_model_pose(params['rotation_matrix'])
        else:
            self.pose_label.setText("未检测到目标或位姿估计失败")
            if self.panel_model: self.panel_model.setTransform(Transform3D())
            if self.panel_axes: self.panel_axes.setTransform(Transform3D())
            for cell in self.panel_cells: cell.setTransform(Transform3D())

    def update_3d_model_pose(self, rmat):
        if self.panel_model is None or self.panel_axes is None: return
        rotation_transform = np.eye(4); rotation_transform[:3, :3] = rmat
        cv_to_gl = np.array([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
        gl_rotation_matrix = cv_to_gl @ rotation_transform
        pg_transform = Transform3D(gl_rotation_matrix)
        self.panel_model.setTransform(pg_transform)
        self.panel_axes.setTransform(pg_transform)
        for cell in self.panel_cells:
            cell.setTransform(pg_transform)

    def closeEvent(self, event):
        if self.video_thread and self.video_thread.isRunning(): self.video_thread.stop()
        if hasattr(self, 'timer'):
            self.timer.stop()
        event.accept()
        
    def update_waves(self):
        """更新海洋波浪动画"""
        x = np.linspace(-10,10,50)
        y = np.linspace(-10,10,50)
        xv, yv = np.meshgrid(x, y)
        self.wave_phase += 0.1
        z = 0.1 * (np.sin(np.sqrt(xv**2 + yv**2) - self.wave_phase) +
                  np.sin(0.8*xv + self.wave_phase*0.7) +
                  np.sin(0.8*yv + self.wave_phase*0.3))
        self.ocean.setData(z=z)
        # 更新STL模型的波浪变换
        if self.stl_model_item is not None:
            self.wave_phase_stl += 0.05
            # 平移分量
            tx = 0.02 * np.sin(self.wave_phase_stl * 0.7)
            ty = 0.02 * np.cos(self.wave_phase_stl * 0.5)
            tz = 0.01 * np.sin(self.wave_phase_stl * 0.3)
            # 旋转分量（度）
            rx = 2.0 * np.sin(self.wave_phase_stl * 0.4)  # 绕X轴
            ry = 1.5 * np.cos(self.wave_phase_stl * 0.6)  # 绕Y轴
            rz = 1.0 * np.sin(self.wave_phase_stl * 0.2)  # 绕Z轴
            # 创建波浪变换
            translate = Transform3D()
            translate.translate(tx, ty, tz)
            rotate = Transform3D()
            rotate.rotate(rx, 1, 0, 0)
            rotate.rotate(ry, 0, 1, 0)
            rotate.rotate(rz, 0, 0, 1)
            self.stl_wave_transform = translate * rotate
            self._update_stl_total_transform()

    # ========== STL模型相关方法 ==========
    def import_stl(self):
        """导入STL文件并显示"""
        if not self.stl_available:
            self.status_bar.showMessage("STL功能不可用，请安装numpy-stl")
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择STL文件", "", "STL文件 (*.stl)")
        if not path:
            return
        try:
            stl_mesh = mesh.Mesh.from_file(path)
            # 获取顶点和面
            vertices = stl_mesh.vectors.reshape(-1, 3)  # (n*3, 3)
            faces = np.arange(len(vertices)).reshape(-1, 3)  # 每个三角形三个顶点
            # 计算模型中心，使其位于原点附近
            center = vertices.mean(axis=0)
            vertices -= center
            # 缩放以适应视图（可选）
            max_dim = np.max(np.ptp(vertices, axis=0))
            if max_dim > 0:
                scale = 0.5 / max_dim  # 使最大尺寸为0.5米
                vertices *= scale
            # 存储原始数据
            self.stl_vertices = vertices
            self.stl_faces = faces
            # 创建网格数据
            mesh_data = gl.MeshData(vertexes=vertices, faces=faces)
            # 创建网格项
            if self.stl_model_item is not None:
                self.view_3d.removeItem(self.stl_model_item)
            self.stl_model_item = gl.GLMeshItem(meshdata=mesh_data, color=(0.2, 0.2, 0.2, 1.0),
                                                smooth=True, drawEdges=True, edgeColor=(1,1,1,0.5))
            self.view_3d.addItem(self.stl_model_item)
            # 重置变换
            self.stl_transform = Transform3D()
            self.stl_manual_transform = Transform3D()
            self.stl_wave_transform = Transform3D()
            self.stl_model_item.setTransform(self.stl_transform)
            # 添加坐标轴
            if self.stl_axes is not None:
                self.view_3d.removeItem(self.stl_axes)
            self.stl_axes = CustomAxisItem(size=0.2, width=3, add_arrows=True)
            self.view_3d.addItem(self.stl_axes)
            self.stl_axes.setTransform(self.stl_transform)
            # 更新UI
            self.reset_stl_ui()
            self.reset_stl_btn.setEnabled(True)
            self.delete_stl_btn.setEnabled(True)
            self.stl_file_label.setText(f"已加载: {os.path.basename(path)}")
            self.status_bar.showMessage(f"STL模型加载成功，顶点数: {len(vertices)}")
        except Exception as e:
            self.status_bar.showMessage(f"STL加载失败: {str(e)}")
            print(f"STL加载错误: {e}")

    def reset_stl_ui(self):
        """重置UI控件到零位置"""
        self.trans_x_slider.setValue(0)
        self.trans_y_slider.setValue(0)
        self.trans_z_slider.setValue(0)
        self.trans_x_spin.setValue(0.0)
        self.trans_y_spin.setValue(0.0)
        self.trans_z_spin.setValue(0.0)
        self.rot_x_slider.setValue(0)
        self.rot_y_slider.setValue(0)
        self.rot_z_slider.setValue(0)
        self.rot_x_spin.setValue(0.0)
        self.rot_y_spin.setValue(0.0)
        self.rot_z_spin.setValue(0.0)
        self.scale_slider.setValue(100)  # 对应1.0
        self.scale_spin.setValue(1.0)

    def reset_stl_position(self):
        """重置STL模型位置和旋转"""
        self.stl_transform = Transform3D()
        self.stl_manual_transform = Transform3D()
        self.stl_wave_transform = Transform3D()
        if self.stl_model_item:
            self.stl_model_item.setTransform(self.stl_transform)
        if self.stl_axes:
            self.stl_axes.setTransform(self.stl_transform)
        self.reset_stl_ui()
        self.status_bar.showMessage("STL位置已重置")

    def delete_stl_model(self):
        """删除STL模型"""
        if self.stl_model_item:
            self.view_3d.removeItem(self.stl_model_item)
            self.stl_model_item = None
        if self.stl_axes:
            self.view_3d.removeItem(self.stl_axes)
            self.stl_axes = None
        self.stl_vertices = None
        self.stl_faces = None
        self.reset_stl_ui()
        self.reset_stl_btn.setEnabled(False)
        self.delete_stl_btn.setEnabled(False)
        self.stl_file_label.setText("未加载STL文件")
        self.status_bar.showMessage("STL模型已删除")

    def update_stl_transform(self):
        """根据滑块值更新变换"""
        # 从滑块获取值（滑块范围-1000到1000，映射到-1.0到1.0米）
        tx = self.trans_x_slider.value() / 1000.0
        ty = self.trans_y_slider.value() / 1000.0
        tz = self.trans_z_slider.value() / 1000.0
        # 旋转滑块范围-1800到1800，映射到-180到180度
        rx = self.rot_x_slider.value() / 10.0  # 因为0.1度精度
        ry = self.rot_y_slider.value() / 10.0
        rz = self.rot_z_slider.value() / 10.0
        # 缩放滑块范围10到500，映射到0.1到5.0
        scale = self.scale_slider.value() / 100.0
        # 更新微调框以匹配
        self.trans_x_spin.setValue(tx)
        self.trans_y_spin.setValue(ty)
        self.trans_z_spin.setValue(tz)
        self.rot_x_spin.setValue(rx)
        self.rot_y_spin.setValue(ry)
        self.rot_z_spin.setValue(rz)
        self.scale_spin.setValue(scale)
        # 应用变换
        self._apply_stl_transform(tx, ty, tz, rx, ry, rz, scale)

    def update_stl_transform_from_spin(self):
        """根据微调框值更新变换"""
        tx = self.trans_x_spin.value()
        ty = self.trans_y_spin.value()
        tz = self.trans_z_spin.value()
        rx = self.rot_x_spin.value()
        ry = self.rot_y_spin.value()
        rz = self.rot_z_spin.value()
        scale = self.scale_spin.value()
        # 更新滑块以匹配
        self.trans_x_slider.setValue(int(tx * 1000))
        self.trans_y_slider.setValue(int(ty * 1000))
        self.trans_z_slider.setValue(int(tz * 1000))
        self.rot_x_slider.setValue(int(rx * 10))
        self.rot_y_slider.setValue(int(ry * 10))
        self.rot_z_slider.setValue(int(rz * 10))
        self.scale_slider.setValue(int(scale * 100))
        # 应用变换
        self._apply_stl_transform(tx, ty, tz, rx, ry, rz, scale)

    def _apply_stl_transform(self, tx, ty, tz, rx, ry, rz, scale=1.0):
        """内部函数：应用平移、旋转和缩放变换（更新手动变换）"""
        if self.stl_model_item is None:
            return
        # 创建平移矩阵
        translate = Transform3D()
        translate.translate(tx, ty, tz)
        # 创建旋转矩阵（按X, Y, Z顺序）
        rotate = Transform3D()
        rotate.rotate(rx, 1, 0, 0)  # 绕X轴
        rotate.rotate(ry, 0, 1, 0)  # 绕Y轴
        rotate.rotate(rz, 0, 0, 1)  # 绕Z轴
        # 创建缩放矩阵
        scale_mat = Transform3D()
        scale_mat.scale(scale, scale, scale)
        # 组合变换：先缩放，再旋转，再平移（顺序重要）
        self.stl_manual_transform = translate * rotate * scale_mat
        self._update_stl_total_transform()

    def _update_stl_total_transform(self):
        """更新总变换（手动变换 * 波浪变换）并应用到模型和坐标轴"""
        if self.stl_model_item is None:
            return
        self.stl_transform = self.stl_manual_transform * self.stl_wave_transform
        self.stl_model_item.setTransform(self.stl_transform)
        if self.stl_axes:
            self.stl_axes.setTransform(self.stl_transform)

def main():
    app = QApplication(sys.argv)
    window = SolarPanelPoseApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
