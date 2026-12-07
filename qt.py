"""
光伏板位姿估计系统 - Qt5界面
支持摄像头和视频文件的实时位姿估计,并提供3D可视化
"""

import sys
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
            
            # 检测第一个光伏板
            corners1 = self.estimator.detect_corners(frame)
            pose_params = {}
            
            if corners1 is not None:
                rotation_matrix1, tvec1 = self.estimator.estimate_pose(corners1)
                if rotation_matrix1 is not None:
                    params1 = self.estimator.calculate_pose_parameters(rotation_matrix1, tvec1)
                    params1['rotation_matrix'] = rotation_matrix1
                    params1['tvec'] = tvec1
                    pose_params['panel1'] = params1
                    result_frame, _ = self.estimator.visualize_results(frame.copy(), corners1, rotation_matrix1, tvec1)
                    frame = result_frame
            
            # 独立检测第二个光伏板
            corners2 = self.estimator.detect_corners(frame)
            if corners2 is not None and not np.array_equal(corners1, corners2):  # 确保不是同一个光伏板
                rotation_matrix2, tvec2 = self.estimator.estimate_pose(corners2)
                if rotation_matrix2 is not None:
                    params2 = self.estimator.calculate_pose_parameters(rotation_matrix2, tvec2)
                    params2['rotation_matrix'] = rotation_matrix2
                    params2['tvec'] = tvec2
                    pose_params['panel2'] = params2
                    result_frame, _ = self.estimator.visualize_results(frame.copy(), corners2, rotation_matrix2, tvec2)
                    frame = result_frame
            
            self.frame_processed.emit(frame, pose_params)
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
        self.fixed_mode = True  # 默认启用固定模式
        self.init_ui()
        self.setup_3d_view()
        self.fixed_mode_btn.setText("固定模式: 开")  # 设置按钮初始文本

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        control_group = QGroupBox("控制面板")
        control_layout = QHBoxLayout(control_group)
        self.source_combo = QComboBox(); self.source_combo.addItems(["摄像头", "视频文件"]); control_layout.addWidget(self.source_combo)
        self.start_btn = QPushButton("开始检测"); self.start_btn.clicked.connect(self.toggle_detection); control_layout.addWidget(self.start_btn)
        self.fixed_mode_btn = QPushButton("固定模式"); self.fixed_mode_btn.clicked.connect(self.toggle_fixed_mode); control_layout.addWidget(self.fixed_mode_btn)
        main_layout.addWidget(control_group)
        
        # 自动执行相机标定和加载模型
        if self.estimator.calibrate_camera('st', chessboard_size=(8, 5), square_size=0.025):
            self.calibrated = True
            self.statusBar().showMessage("相机标定成功")
        else:
            self.statusBar().showMessage("相机标定失败，请检查标定图片")
        
        if self.estimator.load_corner_model(r'C:\Users\a1815\Downloads\c.v2i.yolov8\best.pt'):
            self.statusBar().showMessage("模型加载成功")
        else:
            self.statusBar().showMessage("模型加载失败")
        display_splitter = QSplitter(Qt.Horizontal)
        left_widget = QWidget(); left_layout = QVBoxLayout(left_widget)
        self.video_label = QLabel("视频流将显示在这里"); self.video_label.setAlignment(Qt.AlignCenter); self.video_label.setMinimumSize(640, 480); self.video_label.setStyleSheet("border: 1px solid gray; background-color: black;"); left_layout.addWidget(self.video_label, 1)
        self.pose_label = QLabel("位姿信息将显示在这里"); self.pose_label.setAlignment(Qt.AlignLeft | Qt.AlignTop); self.pose_label.setStyleSheet("font-size: 12pt; padding: 5px; border: 1px solid gray;"); self.pose_label.setFixedHeight(120); left_layout.addWidget(self.pose_label)
        display_splitter.addWidget(left_widget)
        self.view_3d = GLViewWidget(); self.view_3d.setBackgroundColor('k'); display_splitter.addWidget(self.view_3d)
        display_splitter.setSizes([self.width() // 2, self.width() // 2]); main_layout.addWidget(display_splitter, 1)
        status_bar = QStatusBar(); self.setStatusBar(status_bar); status_bar.showMessage("就绪")

    def setup_3d_view(self):
        self.view_3d.setCameraPosition(distance=1.0, elevation=20, azimuth=45)
        
        # 添加简单的黑色背景
        self.view_3d.setBackgroundColor('k')
        
        # 主世界坐标系
        world_grid = gl.GLGridItem(); world_grid.scale(0.5, 0.5, 0.5); self.view_3d.addItem(world_grid)
        world_axes = CustomAxisItem(size=0.3, width=3, add_arrows=True); self.view_3d.addItem(world_axes)
        
        # 光伏板2的独立坐标系 (固定在初始位置)
        self.panel2_offset = np.array([1.0, 0.5, 0])  # 固定位置偏移，确保两个坐标系不重叠
        l, w, h = self.estimator.panel_length, self.estimator.panel_width, self.estimator.panel_height
        verts = np.array([[0,0,0],[l,0,0],[l,w,0],[0,w,0],[0,0,h],[l,0,h],[l,w,h],[0,w,h]]) - np.array([l/2,w/2,h/2])
        faces = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[0,3,7],[0,7,4]])
        colors = np.array([[0.9,0.9,0.9,1]]*4 + [[1,1,1,1]]*4)  # 白色基座
        mesh_data = gl.MeshData(vertexes=verts, faces=faces, vertexColors=colors)
        self.panel_model = gl.GLMeshItem(meshdata=mesh_data, smooth=True, drawEdges=True, edgeColor=(1,1,1,0.3))
        self.panel_axes = CustomAxisItem(size=0.25, width=5, add_arrows=True)
        self.view_3d.addItem(self.panel_axes)
        self.view_3d.addItem(self.panel_model)
        
        # 添加第二个光伏板模型
        self.panel_model2 = gl.GLMeshItem(meshdata=mesh_data, smooth=True, drawEdges=True, edgeColor=(1,1,1,0.3))
        self.panel_axes2 = CustomAxisItem(size=0.25, width=5, add_arrows=True)
        self.view_3d.addItem(self.panel_axes2)
        self.view_3d.addItem(self.panel_model2)
        self.panel_model2.translate(0.5, 0, 0)  # 初始位置偏移

        # 创建光伏板1上的黑色小矩形 (4x9)
        rows, cols = 4, 9
        margin_x, margin_y = l * 0.05, w * 0.05
        cell_area_l, cell_area_w = l - 2 * margin_x, w - 2 * margin_y
        gap_x, gap_y = cell_area_l * 0.02 / cols, cell_area_w * 0.02 / rows
        cell_l, cell_w = (cell_area_l - (cols - 1) * gap_x) / cols, (cell_area_w - (rows - 1) * gap_y) / rows
        
        start_x = -l/2 + margin_x
        start_y = -w/2 + margin_y
        cell_z = h / 2 + 0.001  # 略高于蓝色表面以避免Z-fighting

        # 光伏板1的小矩形
        self.panel1_cells = []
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
                
                self.panel1_cells.append(cell_item)
                self.view_3d.addItem(cell_item)

        # 光伏板2的小矩形 (与光伏板1共享同一世界坐标系)
        self.panel2_cells = []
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
                
                # 初始位置相对于光伏板1的偏移
                cell_item.translate(self.panel2_offset[0], self.panel2_offset[1], self.panel2_offset[2])
                self.panel2_cells.append(cell_item)
                self.view_3d.addItem(cell_item)

    def toggle_detection(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop(); self.start_btn.setText("开始检测"); self.statusBar().showMessage("检测已停止")
        else:
            if not self.calibrated: self.statusBar().showMessage("请先进行相机标定"); return
            if self.estimator.corner_model is None: self.statusBar().showMessage("请先加载角点检测模型"); return
            source = 0
            if self.source_combo.currentText() == "视频文件":
                path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov)")
                if not path: return
                source = path
            self.video_thread = VideoThread(self.estimator); self.video_thread.set_video_source(source); self.video_thread.frame_processed.connect(self.update_frame); self.video_thread.start()
            self.start_btn.setText("停止检测"); self.statusBar().showMessage("检测中...")

    def update_frame(self, frame, params):
        h, w, ch = frame.shape
        q_img = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img); self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        
        pose_text = ""
        if params and 'panel1' in params:
            panel1_params = params['panel1']
            pose_text += (f"光伏板1 位置 (m):  X={panel1_params['position'][0]:.3f}, Y={panel1_params['position'][1]:.3f}, Z={panel1_params['position'][2]:.3f}\n"
                         f"光伏板1 距离: {panel1_params['distance']:.2f}m\n"
                         f"光伏板1 俯仰角 (Pitch): {panel1_params['pitch_angle']:.1f}°\n"
                         f"光伏板1 偏航角 (Yaw):   {panel1_params['yaw_angle']:.1f}°\n"
                         f"光伏板1 滚转角 (Roll):  {panel1_params['roll_angle']:.1f}°\n")
        
        if params and 'panel2' in params:
            panel2_params = params['panel2']
            pose_text += (f"光伏板2 位置 (m):  X={panel2_params['position'][0]:.3f}, Y={panel2_params['position'][1]:.3f}, Z={panel2_params['position'][2]:.3f}\n"
                         f"光伏板2 距离: {panel2_params['distance']:.2f}m\n"
                         f"光伏板2 俯仰角 (Pitch): {panel2_params['pitch_angle']:.1f}°\n"
                         f"光伏板2 偏航角 (Yaw):   {panel2_params['yaw_angle']:.1f}°\n"
                         f"光伏板2 滚转角 (Roll):  {panel2_params['roll_angle']:.1f}°")
        
        if pose_text:
            self.pose_label.setText(pose_text)
            self.update_3d_model_pose(params)
        else:
            self.pose_label.setText("未检测到目标或位姿估计失败")
            if self.panel_model: self.panel_model.setTransform(Transform3D())
            if self.panel_axes: self.panel_axes.setTransform(Transform3D())
            if self.panel_model2: self.panel_model2.setTransform(Transform3D())
            if self.panel_axes2: self.panel_axes2.setTransform(Transform3D())
            # 不清除小矩形的位置，保持它们与光伏板1的关联

    def toggle_fixed_mode(self):
        """切换固定模式"""
        self.fixed_mode = not self.fixed_mode
        self.fixed_mode_btn.setText("固定模式: " + ("开" if self.fixed_mode else "关"))
        self.statusBar().showMessage(f"固定模式 {'开启' if self.fixed_mode else '关闭'}")

    def update_3d_model_pose(self, params):
        if self.panel_model is None or self.panel_axes is None: return
        
        if self.fixed_mode:
            # 固定模式下，两个光伏板都保持位置固定但位姿随检测变化
            if 'panel1' in params:
                panel1_params = params['panel1']
                rotation_transform1 = np.eye(4)
                rotation_transform1[:3, :3] = panel1_params['rotation_matrix']
                cv_to_gl = np.array([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
                gl_rotation_matrix1 = cv_to_gl @ rotation_transform1
                pg_transform1 = Transform3D(gl_rotation_matrix1)
                
                # 只应用旋转，不应用平移
                self.panel_model.setTransform(pg_transform1)
                self.panel_axes.setTransform(pg_transform1)
                for cell in self.panel1_cells:
                    cell.setTransform(pg_transform1)
            
            if 'panel2' in params:
                panel2_params = params['panel2']
                rotation_transform2 = np.eye(4)
                rotation_transform2[:3, :3] = panel2_params['rotation_matrix']
                cv_to_gl = np.array([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
                gl_rotation_matrix2 = cv_to_gl @ rotation_transform2
                pg_transform2 = Transform3D(gl_rotation_matrix2)
                
                # 创建固定位置的变换
                fixed_transform = Transform3D()
                fixed_transform.translate(self.panel2_offset[0], self.panel2_offset[1], self.panel2_offset[2])
                fixed_transform = fixed_transform * pg_transform2
                
                # 应用固定位置+旋转
                self.panel_model2.setTransform(fixed_transform)
                self.panel_axes2.setTransform(fixed_transform)
                for cell in self.panel2_cells:
                    cell.setTransform(fixed_transform)
        else:
            # 正常模式下，使用检测结果更新位置
            if 'panel1' in params:
                panel1_params = params['panel1']
                rotation_transform1 = np.eye(4)
                rotation_transform1[:3, :3] = panel1_params['rotation_matrix']
                cv_to_gl = np.array([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
                gl_rotation_matrix1 = cv_to_gl @ rotation_transform1
                pg_transform1 = Transform3D(gl_rotation_matrix1)
                
                self.panel_model.setTransform(pg_transform1)
                self.panel_axes.setTransform(pg_transform1)
                for cell in self.panel1_cells:
                    cell.setTransform(pg_transform1)
                
                pg_transform2 = Transform3D(gl_rotation_matrix1)
                pg_transform2.translate(self.panel2_offset[0], self.panel2_offset[1], self.panel2_offset[2])
                self.panel_model2.setTransform(pg_transform2)
                self.panel_axes2.setTransform(pg_transform2)
                for cell in self.panel2_cells:
                    cell.setTransform(pg_transform2)

    def closeEvent(self, event):
        if self.video_thread and self.video_thread.isRunning(): self.video_thread.stop()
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
