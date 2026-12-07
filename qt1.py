"""
光伏板位姿估计系统 - Qt5界面
支持摄像头和视频文件的实时位姿估计,并提供3D可视化
"""

import sys
import os
import datetime
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QWidget, QComboBox,
                             QGroupBox, QStatusBar, QSplitter)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap
from solar_panel_pose_estimation import SolarPanelPoseEstimator
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import GLViewWidget
from pyqtgraph.Transform3D import Transform3D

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
        self.recording = False
        self.record_data = []
        self.record_timer = QTimer()
        self.record_timer.timeout.connect(self.record_frame_data)
        self.output_dir = "recordings"
        self.init_ui()
        self.setup_3d_view()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        control_group = QGroupBox("控制面板")
        control_layout = QHBoxLayout(control_group)
        self.calibrate_btn = QPushButton("相机标定"); self.calibrate_btn.clicked.connect(self.calibrate_camera); control_layout.addWidget(self.calibrate_btn)
        self.load_model_btn = QPushButton("加载模型"); self.load_model_btn.clicked.connect(self.load_model); control_layout.addWidget(self.load_model_btn)
        self.source_combo = QComboBox(); self.source_combo.addItems(["摄像头", "视频文件"]); control_layout.addWidget(self.source_combo)
        self.start_btn = QPushButton("开始检测"); self.start_btn.clicked.connect(self.toggle_detection); control_layout.addWidget(self.start_btn)
        self.record_btn = QPushButton("开始记录"); self.record_btn.clicked.connect(self.toggle_recording); control_layout.addWidget(self.record_btn)
        self.test_record_btn = QPushButton("测试记录"); self.test_record_btn.clicked.connect(self.test_recording); control_layout.addWidget(self.test_record_btn)
        self.record_status_label = QLabel("记录状态: 未记录"); control_layout.addWidget(self.record_status_label)
        main_layout.addWidget(control_group)
        display_splitter = QSplitter(Qt.Horizontal)
        left_widget = QWidget(); left_layout = QVBoxLayout(left_widget)
        self.video_label = QLabel("视频流将显示在这里"); self.video_label.setAlignment(Qt.AlignCenter); self.video_label.setMinimumSize(640, 480); self.video_label.setStyleSheet("border: 1px solid gray; background-color: black;"); left_layout.addWidget(self.video_label, 1)
        self.pose_label = QLabel("位姿信息将显示在这里"); self.pose_label.setAlignment(Qt.AlignLeft | Qt.AlignTop); self.pose_label.setStyleSheet("font-size: 12pt; padding: 5px; border: 1px solid gray;"); self.pose_label.setFixedHeight(120); left_layout.addWidget(self.pose_label)
        display_splitter.addWidget(left_widget)
        self.view_3d = GLViewWidget(); self.view_3d.setBackgroundColor('k'); display_splitter.addWidget(self.view_3d)
        display_splitter.setSizes([self.width() // 2, self.width() // 2]); main_layout.addWidget(display_splitter, 1)
        self.status_bar = QStatusBar(); self.setStatusBar(self.status_bar); self.status_bar.showMessage("就绪")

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
        if self.estimator.load_corner_model(r'C:\Users\a1815\Downloads\c.v2i.yolov8\5.11best\best (4).pt'):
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
        self.current_frame = frame.copy()
        self.current_params = params.copy() if params else None
        if params and 'rotation_matrix' in params:
            position = params.get('position', [0, 0, 0])  # 添加默认值处理
            pose_text = (f"位置 (m):  X={position[0]:.3f}, Y={position[1]:.3f}, Z={position[2]:.3f}\n"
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
        if self.recording:
            self.stop_recording()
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

    def toggle_recording(self):
        """切换记录状态"""
        if self.recording:
            self.stop_recording()
            self.record_btn.setText("开始记录")
            self.status_bar.showMessage("记录已停止")
        else:
            self.start_recording()
            self.record_btn.setText("停止记录")
            self.status_bar.showMessage("记录中...")

    def start_recording(self):
        """开始记录数据"""
        import os
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        self.record_data = []
        self.recording = True
        self.record_timer.start(1000)  # 每秒记录一次
        self.record_status_label.setText("记录状态: 记录中...")
        self.record_status_label.setStyleSheet("color: green;")

    def stop_recording(self):
        """停止记录并保存数据"""
        self.record_timer.stop()
        self.recording = False
        if self.record_data:  # 只有有数据时才保存
            self.save_record_data()
        self.record_status_label.setText("记录状态: 未记录")
        self.record_status_label.setStyleSheet("color: black;")

    def test_recording(self):
        """测试记录功能"""
        if not hasattr(self, 'current_frame'):
            self.status_bar.showMessage("请先开始检测获取视频帧")
            return
            
        # 模拟5秒的记录过程
        self.start_recording()
        for i in range(5):
            self.record_frame_data()
            self.status_bar.showMessage(f"测试记录中... {i+1}/5")
            QApplication.processEvents()  # 更新UI
            import time
            time.sleep(1)
            
        self.stop_recording()
        self.status_bar.showMessage("测试记录完成，请检查recordings目录")

    def record_frame_data(self):
        """记录当前帧的数据和截图"""
        if not hasattr(self, 'current_frame') or not self.current_params:
            return
            
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # 添加毫秒精度
        
        # 保存截图
        frame_path = os.path.join(self.output_dir, f"frame_{timestamp}.jpg")
        cv2.imwrite(frame_path, cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR))
        
        # 记录数据
        data_entry = {
            "timestamp": timestamp,
            "position_x": self.current_params.get('position', [0,0,0])[0],
            "position_y": self.current_params.get('position', [0,0,0])[1],
            "position_z": self.current_params.get('position', [0,0,0])[2],
            "distance": self.current_params.get('distance', 0),
            "pitch_angle": self.current_params.get('pitch_angle', 0),
            "yaw_angle": self.current_params.get('yaw_angle', 0),
            "roll_angle": self.current_params.get('roll_angle', 0),
            "rotation_matrix": self.current_params.get('rotation_matrix', np.eye(3)).tolist(),
            "frame_path": frame_path
        }
        self.record_data.append(data_entry)
        
        # 更新状态显示
        self.record_status_label.setText(f"记录状态: 已记录 {len(self.record_data)} 帧")

    def save_record_data(self):
        """保存记录数据到CSV文件"""
        if not self.record_data:
            return
            
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(self.output_dir, f"record_{timestamp}.csv")
        
        import csv
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
            fieldnames = ['timestamp', 'position_x', 'position_y', 'position_z', 
                         'distance', 'pitch_angle', 'yaw_angle', 'roll_angle', 'frame_path']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for entry in self.record_data:
                pos = entry.get('position', [0, 0, 0])  # 添加默认值处理
                writer.writerow({
                    'timestamp': entry['timestamp'],
                    'position_x': pos[0],
                    'position_y': pos[1],
                    'position_z': pos[2],
                    'distance': entry['distance'],
                    'pitch_angle': entry['pitch_angle'],
                    'yaw_angle': entry['yaw_angle'],
                    'roll_angle': entry['roll_angle'],
                    'frame_path': entry['frame_path']
                })
        
        self.status_bar.showMessage(f"记录已保存到 {csv_path}")

def main():
    app = QApplication(sys.argv)
    window = SolarPanelPoseApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
