import sys
sys.path.insert(0, '.')
from PyQt5.QtWidgets import QApplication
from qt3 import SolarPanelPoseApp

app = QApplication([])
window = SolarPanelPoseApp()
# 不显示窗口
print("摄像头模型:", window.camera_model)
print("摄像头坐标轴:", window.camera_axes)
# 触发一次波浪更新
window.update_waves()
print("波浪更新完成")
# 检查变换
if window.camera_model:
    print("摄像头模型位置:", window.camera_model.transform().translation())
window.close()
print("测试通过")