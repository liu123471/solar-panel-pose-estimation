import sys
sys.path.insert(0, '.')
from qt3 import SolarPanelPoseApp
from PyQt5.QtWidgets import QApplication
import threading
import time

def test():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    window = SolarPanelPoseApp()
    # 不显示窗口，仅检查属性
    print("摄像头模型:", window.camera_model)
    print("摄像头坐标轴:", window.camera_axes)
    # 触发一次波浪更新
    window.update_waves()
    print("波浪更新完成")
    # 清理
    window.close()
    print("测试通过")

if __name__ == "__main__":
    test()