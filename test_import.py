import sys
sys.path.insert(0, '.')
import importlib.util
spec = importlib.util.spec_from_file_location("try_module", "try.py")
try_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(try_module)
print("导入成功")
app = try_module.SolarPanelPoseApp()
print("应用实例创建成功")