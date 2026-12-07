"""运行：python test_lunwen_multi.py；不启动摄像头、不依赖模型权重。"""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
MODULES = ('numpy', 'cv2', 'ultralytics', 'PyQt5', 'pyqtgraph', 'OpenGL')
AVAILABLE = {name: importlib.util.find_spec(name) is not None for name in MODULES}
print('Python:', sys.executable)
print('Dependencies:', AVAILABLE)

if AVAILABLE['PyQt5']:
    from PyQt5.QtCore import qInstallMessageHandler

    QT_NOISE = (
        'QOpenGLWidget is not supported on this platform',
        'QFontDatabase: Cannot find font directory',
        'Note that Qt no longer ships fonts',
    )

    def _filter_qt_messages(mode, context, message):
        if not any(text in message for text in QT_NOISE):
            sys.stderr.write(message + '\n')

    qInstallMessageHandler(_filter_qt_messages)


class SyntaxTests(unittest.TestCase):
    def test_sources(self):
        for path in (ROOT / 'solar_panel_pose_estimation.py', ROOT / '__pycache__' / 'lunwen.py'):
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


@unittest.skipUnless(all(AVAILABLE[name] for name in ('numpy', 'cv2', 'ultralytics')),
                     '缺少检测模块依赖')
class DetectionTests(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        from solar_panel_pose_estimation import SolarPanelPoseEstimator
        self.cv2, self.np = cv2, np
        self.estimator = SolarPanelPoseEstimator()

    def result(self, count=8, low_keypoint=False):
        np = self.np

        class Tensor:
            def __init__(self, data):
                self.data = np.asarray(data, dtype=np.float32)

            def cpu(self):
                return self

            def numpy(self):
                return self.data

        points = []
        for index in range(count):
            x = 20 + index * 50
            points.append([[x, 20], [x + 30, 20], [x + 30, 40], [x, 40]])
        conf = np.full((count, 4), 0.9)
        if low_keypoint:
            conf[0, 0] = 0.1
        return SimpleNamespace(
            keypoints=SimpleNamespace(xy=Tensor(points), conf=Tensor(conf)),
            boxes=SimpleNamespace(conf=Tensor(np.full(count, 0.9))))

    def test_six_independent_targets(self):
        self.estimator.corner_model = lambda image, **kwargs: [self.result()]
        panels = self.estimator.detect_panels(self.np.zeros((100, 500, 3)))
        self.assertEqual(len(panels), 6)
        self.assertTrue(all(panel['corners'].shape == (4, 2) for panel in panels))
        self.assertLess(panels[0]['corners'][0, 0], panels[-1]['corners'][0, 0])

    def test_low_confidence_rejected(self):
        self.estimator.corner_model = lambda image, **kwargs: [self.result(6, True)]
        self.assertEqual(len(self.estimator.detect_panels(None)), 5)

    def test_non_contiguous_keypoints(self):
        # 模拟 YOLO 从 (x, y, confidence) 数据切出 xy 的非连续视图。
        result = self.result(6)
        data = self.np.ones((6, 4, 3), dtype=self.np.float32)
        data[:, :, :2] = result.keypoints.xy.data
        result.keypoints.xy.data = data[:, :, :2]
        self.assertFalse(result.keypoints.xy.data.flags.c_contiguous)
        self.estimator.corner_model = lambda image, **kwargs: [result]
        panels = self.estimator.detect_panels(None)
        self.assertEqual(len(panels), 6)
        self.assertTrue(all(panel['corners'].flags.c_contiguous for panel in panels))

    def test_empty_results(self):
        self.estimator.corner_model = lambda image, **kwargs: [SimpleNamespace(keypoints=None)]
        self.assertEqual(self.estimator.detect_panels(None), [])

    def test_synthetic_pose(self):
        np, cv2 = self.np, self.cv2
        self.estimator.camera_matrix = np.array([[800., 0, 320], [0, 800., 240], [0, 0, 1]])
        self.estimator.dist_coeffs = np.zeros(5)
        expected = np.array([[0.1], [-0.05], [1.5]])
        points, _ = cv2.projectPoints(self.estimator.object_points_3d[:4],
                                      np.array([0.1, 0.2, 0.05]), expected,
                                      self.estimator.camera_matrix, self.estimator.dist_coeffs)
        rotation, translation = self.estimator.estimate_panel_pose(points.reshape(4, 2))
        self.assertIsNotNone(rotation)
        np.testing.assert_allclose(translation, expected, atol=1e-4)

    def test_uncalibrated(self):
        self.assertEqual(self.estimator.estimate_panel_pose(self.np.zeros((4, 2))), (None, None))


@unittest.skipUnless(all(AVAILABLE.values()), '缺少界面或检测依赖')
class InterfaceTests(unittest.TestCase):
    def test_six_rows_and_clear(self):
        from PyQt5.QtWidgets import QApplication
        import numpy as np
        spec = importlib.util.spec_from_file_location('lunwen_test', ROOT / '__pycache__' / 'lunwen.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        app = QApplication.instance() or QApplication([])
        window = module.SolarPanelPoseApp()
        try:
            from unittest.mock import patch
            with patch.object(window.estimator, 'load_corner_model', return_value=True) as load:
                window.load_model()
                load.assert_called_once_with(
                    r'C:\Users\a1815\Downloads\c.v2i.yolov8\best (5).pt')
                self.assertEqual(window.status_bar.currentMessage(), '模型加载成功')
            with patch.object(window.estimator, 'load_corner_model', return_value=False):
                window.load_model()
                self.assertEqual(window.status_bar.currentMessage(), '模型加载失败')
            poses = [dict(panel_id=i, position=[i * 0.1, 0, 1.5], distance=1.5,
                          pitch_angle=0, yaw_angle=0, roll_angle=0, confidence=0.9,
                          rotation_matrix=np.eye(3)) for i in range(1, 7)]
            window.update_poses(poses)
            self.assertEqual(window.table.rowCount(), 6)
            self.assertEqual(window.table.item(5, 1).text(), '0.600')
            self.assertTrue(all(item.visible() for axes in window.target_axes for item in axes))
            self.assertEqual(window.coordinate_count_label.text(), '当前显示：6/6 组动态坐标系')
            for index, axes in enumerate(window.target_axes):
                expected_center = window.display_rotation @ np.asarray(poses[index]['position'])
                for item in axes:
                    np.testing.assert_allclose(item.pos[0], expected_center, atol=1e-6)
            original_distance = window.view_3d.opts['distance']
            reference_positions = [item.pos.copy() for item in window.reference_axes]
            self.assertGreater(window.reference_axis_length,
                               min(window.estimator.panel_length, window.estimator.panel_width) * 0.6)
            # 手动缩放不被检测更新覆盖；点击重置后才扩大取景。
            window.view_3d.setCameraPosition(distance=2.5)
            for pose in poses:
                pose['position'][2] += 10
            window.update_poses(poses)
            self.assertAlmostEqual(window.view_3d.opts['distance'], 2.5)
            window.fit_view_btn.click()
            self.assertGreater(window.view_3d.opts['distance'], original_distance)
            for item, expected in zip(window.reference_axes, reference_positions):
                np.testing.assert_array_equal(item.pos, expected)
                self.assertTrue(item.visible())
            # 中心点、六组动态轴、固定三轴及参考网格。
            self.assertEqual(len(window.view_3d.items), 1 + 6 * 3 + 3 + 1)
            old_axis = window.target_axes[0][0].pos.copy()
            poses[0]['position'] = [0.4, 0.2, 1.8]
            poses[0]['rotation_matrix'] = np.array([[0., -1., 0.],
                                                      [1., 0., 0.],
                                                      [0., 0., 1.]])
            window.update_poses(poses)
            origin = window.display_rotation @ np.asarray(poses[0]['position'])
            axis_length = min(window.estimator.panel_length, window.estimator.panel_width) * 0.6
            endpoint = origin + (window.display_rotation @ poses[0]['rotation_matrix'])[:, 0] * axis_length
            np.testing.assert_allclose(window.target_axes[0][0].pos, [origin, endpoint], atol=1e-6)
            self.assertFalse(np.allclose(old_axis, window.target_axes[0][0].pos))
            window.update_poses([])
            self.assertEqual(window.table.item(5, 1).text(), '—')
            self.assertTrue(all(not item.visible() for axes in window.target_axes for item in axes))
            self.assertEqual(window.coordinate_count_label.text(), '当前显示：0/6 组动态坐标系')
            for item, expected in zip(window.reference_axes, reference_positions):
                np.testing.assert_array_equal(item.pos, expected)
                self.assertTrue(item.visible())
            self.assertTrue(window.reference_grid.visible())
            window.update_frame(np.zeros((480, 640, 3), dtype=np.uint8), [])
            self.assertFalse(window.video_label.pixmap().isNull())
            self.assertFalse(hasattr(window, 'panel_model'))
            app.processEvents()
        finally:
            window.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)