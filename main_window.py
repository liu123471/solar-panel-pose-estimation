import sys
import cv2
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
from ultralytics import YOLO

class VideoDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv8 实时视频检测")
        self.setGeometry(100, 100, 800, 600)
        
        # 主控件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        
        # 视频显示标签
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.layout.addWidget(self.video_label)
        
        # 控制按钮
        self.btn_open = QPushButton("打开视频")
        self.btn_open.clicked.connect(self.open_video)
        self.layout.addWidget(self.btn_open)
        
        # 视频处理变量
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # 加载YOLOv8模型
        self.model = YOLO('best.pt')  # 使用当前目录的best.pt模型
        
    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "打开视频文件", "", "视频文件 (*.mp4 *.avi *.mov)"
        )
        if file_name:
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(file_name)
            self.timer.start(30)  # 30ms更新一帧
    
    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # YOLOv8检测
            results = self.model(frame)
            annotated_frame = results[0].plot()  # 获取带检测结果的帧
            
            # 转换OpenCV图像为Qt格式
            rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            
            # 显示到界面
            self.video_label.setPixmap(pixmap.scaled(
                self.video_label.width(), 
                self.video_label.height(),
                Qt.KeepAspectRatio
            ))
        else:
            self.timer.stop()
            self.cap.release()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VideoDetectionApp()
    window.show()
    sys.exit(app.exec_())
