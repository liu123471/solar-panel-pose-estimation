"""
光伏板位姿记录界面
用于实时显示和记录每一帧的光伏板模型画面
"""

import os
import datetime
import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QListWidget, QListWidgetItem, 
                             QGroupBox, QSplitter, QFileDialog, QMessageBox)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QIcon
import csv

class RecordWindow(QWidget):
    """独立的记录界面窗口"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("光伏板位姿记录界面")
        self.setGeometry(200, 200, 1200, 800)
        self.recording = False
        self.record_data = []
        self.output_dir = "recordings"
        self.current_frame = None
        self.current_params = None
        
        # 创建定时器用于自动记录
        self.record_timer = QTimer()
        self.record_timer.timeout.connect(self.record_frame_data)
        
        self.init_ui()
        
    def init_ui(self):
        """初始化界面"""
        main_layout = QHBoxLayout(self)
        
        # 左侧：视频和位姿显示
        left_panel = QVBoxLayout()
        
        # 视频显示区域
        video_group = QGroupBox("实时视频")
        video_layout = QVBoxLayout()
        self.video_label = QLabel("等待接收视频流...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid #ccc; background-color: black;")
        video_layout.addWidget(self.video_label)
        video_group.setLayout(video_layout)
        left_panel.addWidget(video_group)
        
        # 位姿信息显示
        pose_group = QGroupBox("位姿信息")
        pose_layout = QVBoxLayout()
        self.pose_label = QLabel("等待位姿数据...")
        self.pose_label.setStyleSheet("font-size: 11pt; padding: 10px; background-color: #f5f5f5;")
        self.pose_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.pose_label.setFixedHeight(150)
        pose_layout.addWidget(self.pose_label)
        pose_group.setLayout(pose_layout)
        left_panel.addWidget(pose_group)
        
        # 右侧：记录控制和管理
        right_panel = QVBoxLayout()
        
        # 记录控制
        control_group = QGroupBox("记录控制")
        control_layout = QVBoxLayout()
        
        self.record_btn = QPushButton("开始记录")
        self.record_btn.clicked.connect(self.toggle_recording)
        self.record_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        control_layout.addWidget(self.record_btn)
        
        self.status_label = QLabel("状态: 未记录")
        self.status_label.setStyleSheet("font-size: 10pt; color: blue; padding: 5px;")
        control_layout.addWidget(self.status_label)
        
        self.clear_btn = QPushButton("清空记录")
        self.clear_btn.clicked.connect(self.clear_records)
        self.clear_btn.setEnabled(False)
        control_layout.addWidget(self.clear_btn)
        
        self.save_btn = QPushButton("保存记录")
        self.save_btn.clicked.connect(self.save_records)
        self.save_btn.setEnabled(False)
        control_layout.addWidget(self.save_btn)
        
        control_group.setLayout(control_layout)
        right_panel.addWidget(control_group)
        
        # 记录列表
        list_group = QGroupBox("记录列表")
        list_layout = QVBoxLayout()
        
        self.record_list = QListWidget()
        self.record_list.setMinimumWidth(300)
        self.record_list.itemClicked.connect(self.on_record_item_clicked)
        list_layout.addWidget(self.record_list)
        
        list_group.setLayout(list_layout)
        right_panel.addWidget(list_group)
        
        # 缩略图预览
        preview_group = QGroupBox("帧预览")
        preview_layout = QVBoxLayout()
        self.preview_label = QLabel("点击记录项预览")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(300, 200)
        self.preview_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        preview_layout.addWidget(self.preview_label)
        preview_group.setLayout(preview_layout)
        right_panel.addWidget(preview_group)
        
        # 添加面板到主布局
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        
        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([800, 400])
        
        main_layout.addWidget(splitter)
        
    def update_frame(self, frame, params):
        """更新视频帧和位姿信息"""
        # 更新当前帧数据
        self.current_frame = frame.copy() if frame is not None else None
        self.current_params = params.copy() if params else None
        
        # 更新视频显示
        if frame is not None:
            h, w, ch = frame.shape
            q_img = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(q_img)
            self.video_label.setPixmap(pixmap.scaled(
                self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        
        # 更新位姿信息
        if params and 'rotation_matrix' in params:
            position = params.get('position', [0, 0, 0])
            pose_text = (
                f"位置 (m):\n"
                f"  X: {position[0]:.3f}, Y: {position[1]:.3f}, Z: {position[2]:.3f}\n"
                f"距离: {params['distance']:.2f} m\n"
                f"俯仰角 (Pitch): {params['pitch_angle']:.1f}°\n"
                f"偏航角 (Yaw):   {params['yaw_angle']:.1f}°\n"
                f"滚转角 (Roll):  {params['roll_angle']:.1f}°"
            )
            self.pose_label.setText(pose_text)
            self.pose_label.setStyleSheet(
                "font-size: 11pt; padding: 10px; background-color: #e8f5e9;")
        else:
            self.pose_label.setText("未检测到目标或位姿估计失败")
            self.pose_label.setStyleSheet(
                "font-size: 11pt; padding: 10px; background-color: #ffebee;")
        
        # 如果正在记录，自动记录当前帧
        if self.recording and self.current_frame is not None and self.current_params:
            self.record_frame_data()
    
    def toggle_recording(self):
        """切换记录状态"""
        if self.recording:
            self.stop_recording()
        else:
            self.start_recording()
    
    def start_recording(self):
        """开始记录"""
        self.recording = True
        self.record_btn.setText("停止记录")
        self.record_btn.setStyleSheet("font-size: 12pt; padding: 10px; background-color: #ff4444; color: white;")
        self.status_label.setText("状态: 记录中...")
        self.status_label.setStyleSheet("font-size: 10pt; color: green; padding: 5px;")
        self.clear_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        
        # 确保输出目录存在
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # 清空之前的记录数据
        self.record_data = []
        self.record_list.clear()
        
        self.status_label.setText(f"状态: 记录中... (0 帧)")
    
    def stop_recording(self):
        """停止记录"""
        self.recording = False
        self.record_btn.setText("开始记录")
        self.record_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        self.status_label.setText(f"状态: 记录完成 ({len(self.record_data)} 帧)")
        self.status_label.setStyleSheet("font-size: 10pt; color: blue; padding: 5px;")
        
        if len(self.record_data) > 0:
            self.clear_btn.setEnabled(True)
            self.save_btn.setEnabled(True)
    
    def record_frame_data(self):
        """记录当前帧的数据"""
        if not self.recording or self.current_frame is None or not self.current_params:
            return
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        
        # 创建记录项
        data_entry = {
            "timestamp": timestamp,
            "position_x": self.current_params.get('position', [0, 0, 0])[0],
            "position_y": self.current_params.get('position', [0, 0, 0])[1],
            "position_z": self.current_params.get('position', [0, 0, 0])[2],
            "distance": self.current_params.get('distance', 0),
            "pitch_angle": self.current_params.get('pitch_angle', 0),
            "yaw_angle": self.current_params.get('yaw_angle', 0),
            "roll_angle": self.current_params.get('roll_angle', 0),
            "frame": self.current_frame.copy(),  # 保存帧数据
            "frame_path": None  # 将在保存时设置
        }
        
        self.record_data.append(data_entry)
        
        # 更新列表显示
        item_text = f"帧 {len(self.record_data):03d} - {timestamp}"
        item = QListWidgetItem(item_text)
        item.setData(Qt.UserRole, len(self.record_data) - 1)  # 保存索引
        self.record_list.addItem(item)
        
        # 更新状态
        self.status_label.setText(f"状态: 记录中... ({len(self.record_data)} 帧)")
    
    def on_record_item_clicked(self, item):
        """当记录项被点击时显示预览"""
        index = item.data(Qt.UserRole)
        if index is not None and index < len(self.record_data):
            frame = self.record_data[index]['frame']
            # 显示缩略图
            h, w, ch = frame.shape
            q_img = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(q_img)
            self.preview_label.setPixmap(pixmap.scaled(
                self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def clear_records(self):
        """清空记录"""
        reply = QMessageBox.question(self, '确认清空', '确定要清空所有记录吗？',
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.record_data = []
            self.record_list.clear()
            self.preview_label.setText("点击记录项预览")
            self.clear_btn.setEnabled(False)
            self.save_btn.setEnabled(False)
            self.status_label.setText("状态: 记录已清空")
    
    def save_records(self):
        """保存记录到文件"""
        if not self.record_data:
            QMessageBox.warning(self, '警告', '没有可保存的记录！')
            return
        
        # 生成时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存所有帧图片
        for i, entry in enumerate(self.record_data):
            frame_path = os.path.join(self.output_dir, f"frame_{timestamp}_{i+1:03d}.jpg")
            cv2.imwrite(frame_path, cv2.cvtColor(entry['frame'], cv2.COLOR_RGB2BGR))
            entry['frame_path'] = frame_path
        
        # 保存CSV数据
        csv_path = os.path.join(self.output_dir, f"record_{timestamp}.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
            fieldnames = ['timestamp', 'position_x', 'position_y', 'position_z', 
                         'distance', 'pitch_angle', 'yaw_angle', 'roll_angle', 'frame_path']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for entry in self.record_data:
                writer.writerow({
                    'timestamp': entry['timestamp'],
                    'position_x': entry['position_x'],
                    'position_y': entry['position_y'],
                    'position_z': entry['position_z'],
                    'distance': entry['distance'],
                    'pitch_angle': entry['pitch_angle'],
                    'yaw_angle': entry['yaw_angle'],
                    'roll_angle': entry['roll_angle'],
                    'frame_path': entry['frame_path']
                })
        
        QMessageBox.information(self, '保存成功', 
                              f'记录已保存到:\n{csv_path}\n\n共保存 {len(self.record_data)} 帧')
        
        self.status_label.setText(f"状态: 已保存 ({len(self.record_data)} 帧)")
