"""
测试奥比中光336L摄像头陀螺仪功能的简单脚本
"""

import sys
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QLabel, QPushButton, QTextEdit
from PyQt5.QtCore import QTimer, Qt
from orbbec_gyro import OrbbecGyroManager

class TestGyroWindow(QMainWindow):
    """测试陀螺仪功能的窗口"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("奥比中光336L陀螺仪测试")
        self.setGeometry(100, 100, 600, 400)
        
        # 初始化陀螺仪管理器
        try:
            print("正在初始化奥比中光336L陀螺仪管理器...")
            self.gyro_manager = OrbbecGyroManager(simulate_mode=True)  # 使用模拟模式
            print(f"陀螺仪管理器初始化成功，连接状态: {self.gyro_manager.connected}")
            print(f"模式: {'模拟模式' if self.gyro_manager.simulate_mode else '真实设备模式'}")
        except Exception as e:
            print(f"陀螺仪初始化失败: {e}")
            self.gyro_manager = OrbbecGyroManager(simulate_mode=True)  # 使用模拟模式
            
        self.init_ui()
        self.setup_timers()
        
    def init_ui(self):
        """初始化用户界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # 状态标签
        self.status_label = QLabel("陀螺仪状态: 正在初始化...")
        self.status_label.setStyleSheet("font-size: 14pt; font-weight: bold;")
        layout.addWidget(self.status_label)
        
        # 陀螺仪数据显示
        self.gyro_data_text = QTextEdit()
        self.gyro_data_text.setReadOnly(True)
        self.gyro_data_text.setMinimumHeight(200)
        layout.addWidget(self.gyro_data_text)
        
        # 控制按钮
        btn_layout = QVBoxLayout()
        
        toggle_sim_btn = QPushButton("切换模拟/真实模式")
        toggle_sim_btn.clicked.connect(self.toggle_simulation_mode)
        btn_layout.addWidget(toggle_sim_btn)
        
        reset_btn = QPushButton("重置陀螺仪数据")
        reset_btn.clicked.connect(self.reset_gyro_data)
        btn_layout.addWidget(reset_btn)
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
        
    def setup_timers(self):
        """设置定时器"""
        # 更新陀螺仪数据的定时器
        self.data_timer = QTimer()
        self.data_timer.timeout.connect(self.update_gyro_data)
        self.data_timer.start(100)  # 每100ms更新一次
        
        # 更新UI显示的定时器
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self.update_ui)
        self.ui_timer.start(200)  # 每200ms更新一次UI
        
    def toggle_simulation_mode(self):
        """切换模拟/真实模式"""
        try:
            new_simulate_mode = not self.gyro_manager.simulate_mode
            self.gyro_manager.simulate_mode = new_simulate_mode
            mode = "模拟模式" if new_simulate_mode else "真实设备模式"
            self.status_label.setText(f"陀螺仪状态: {mode}")
            self.gyro_data_text.append(f"已切换到{mode}")
        except Exception as e:
            self.gyro_data_text.append(f"切换模式失败: {e}")
            
    def reset_gyro_data(self):
        """重置陀螺仪数据"""
        try:
            if self.gyro_manager:
                self.gyro_manager.reset_filters()
                self.gyro_data_text.append("陀螺仪数据已重置")
        except Exception as e:
            self.gyro_data_text.append(f"重置数据失败: {e}")
            
    def update_gyro_data(self):
        """更新陀螺仪数据"""
        try:
            if self.gyro_manager and self.gyro_manager.is_device_connected():
                self.gyro_manager.update_gyro_data()
        except Exception as e:
            print(f"更新陀螺仪数据失败: {e}")
            
    def update_ui(self):
        """更新用户界面"""
        try:
            if self.gyro_manager is None:
                self.status_label.setText("陀螺仪状态: 未初始化")
                return
                
            if not self.gyro_manager.connected:
                self.status_label.setText("陀螺仪状态: 未连接")
                return
                
            # 获取陀螺仪状态
            status = self.gyro_manager.get_status()
            mode = "模拟模式" if self.gyro_manager.simulate_mode else "真实设备模式"
            
            # 更新状态标签
            self.status_label.setText(f"陀螺仪状态: 已连接 ({mode})")
            
            # 更新陀螺仪数据显示
            display_text = f"""
=========== 陀螺仪数据 ===========
【姿态角】
俯仰角 (Pitch): {status['pitch']:.2f}°
偏航角 (Yaw):   {status['yaw']:.2f}°
滚转角 (Roll):  {status['roll']:.2f}°

【角速度】 (X,Y,Z)
X: {status['gyro_rates'][0]:.2f}°/s
Y: {status['gyro_rates'][1]:.2f}°/s
Z: {status['gyro_rates'][2]:.2f}°/s

【加速度】 (X,Y,Z)
X: {status['acceleration'][0]:.2f} m/s²
Y: {status['acceleration'][1]:.2f} m/s²
Z: {status['acceleration'][2]:.2f} m/s²

【模式】
连接状态: {status['connected']}
工作模式: {status['mode']}
更新时间: {status['timestamp']:.2f}s
================================
"""
            
            # 只保留最近几行
            lines = self.gyro_data_text.toPlainText().split('\n')
            if len(lines) > 30:  # 保持30行以内的显示
                self.gyro_data_text.clear()
                self.gyro_data_text.append('\n'.join(lines[-20:]))
                
            self.gyro_data_text.append(display_text)
            
        except Exception as e:
            self.status_label.setText(f"陀螺仪状态: 错误 - {str(e)}")
            
    def closeEvent(self, event):
        """关闭事件"""
        try:
            if hasattr(self, 'data_timer'):
                self.data_timer.stop()
            if hasattr(self, 'ui_timer'):
                self.ui_timer.stop()
        except Exception as e:
            print(f"关闭定时器失败: {e}")
            
        event.accept()

def main():
    """主函数"""
    app = QApplication(sys.argv)
    window = TestGyroWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()