import sys
sys.path.insert(0, '.')
from PyQt5.QtWidgets import QApplication
from qt3 import SolarPanelPoseApp
import time

app = QApplication([])
window = SolarPanelPoseApp()
window.show()
# 等待一小段时间让窗口初始化
time.sleep(0.5)
print("应用程序启动成功，摄像头模型:", window.camera_model)
window.close()
print("测试通过")