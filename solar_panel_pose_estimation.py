"""
光伏板位姿估计系统 - 结合角点检测模型和PNP算法
使用训练好的YOLOv8模型检测光伏板角点，然后进行位姿估计
"""

import cv2
import numpy as np
from ultralytics import YOLO
import glob
import os

class SolarPanelPoseEstimator:
    def __init__(self, panel_length=0.35, panel_width=0.24, panel_height=0.015):
        """
        初始化光伏板位姿估计器
        :param panel_length: 光伏板长度 (m)
        :param panel_width: 光伏板宽度 (m)
        :param panel_height: 光伏板高度/厚度 (m)
        """
        self.panel_length = panel_length
        self.panel_width = panel_width
        self.panel_height = panel_height
        
        # 相机参数
        self.camera_matrix = None
        self.dist_coeffs = None
        
        # YOLO模型
        self.corner_model = None
        
        # 定义光伏板的3D点坐标（真实世界坐标）
        self.object_points_3d = self.create_3d_model()
        
        print(f"✅ 光伏板3D模型已创建")
        print(f"📏 尺寸: {panel_length}m × {panel_width}m × {panel_height}m")
    
    def create_3d_model(self):
        """
        创建光伏板3D模型
        坐标系定义：光伏板平面为XY平面，中心在原点
        """
        half_length = self.panel_length / 2
        half_width = self.panel_width / 2
        
        # 四个角点 + 中心点
        return np.array([
            [-half_length, -half_width, 0],  # 左下角
            [half_length, -half_width, 0],   # 右下角
            [half_length, half_width, 0],    # 右上角
            [-half_length, half_width, 0],   # 左上角
            [0, 0, 0]                        # 中心点
        ], dtype=np.float32)
    
    def calibrate_camera(self, calibration_dir, chessboard_size=(8, 5), square_size=0.025):
        """
        相机标定函数
        :param calibration_dir: 标定图片目录
        :param chessboard_size: 棋盘格内角点数量 (列数-1, 行数-1)
        :param square_size: 每个方格的实际大小（米）
        """
        print("开始相机标定...")
        
        # 准备3D点（真实世界坐标）
        objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        objp *= square_size
        
        # 存储3D点和2D点
        objpoints = []  # 真实世界的3D点
        imgpoints = []  # 图像中的2D点
        
        # 读取标定图片
        images = glob.glob(os.path.join(calibration_dir, '*.jpg'))
        
        if not images:
            print("错误：未找到标定图片")
            return False
        
        print(f"找到 {len(images)} 张标定图片")
        
        for fname in images:
            img = cv2.imread(fname)
            if img is None:
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 查找棋盘格角点
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
            
            if ret:
                objpoints.append(objp)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), 
                                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                imgpoints.append(corners_refined)
        
        # 进行相机标定
        ret, self.camera_matrix, self.dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, gray.shape[::-1], None, None)
        
        if ret:
            print("✅ 相机标定成功！")
            print(f"相机内参矩阵：\n{self.camera_matrix}")
            return True
        else:
            print("❌ 相机标定失败")
            return False
    
    def load_corner_model(self, model_path):
        """
        加载角点检测模型
        :param model_path: 模型文件路径
        """
        try:
            self.corner_model = YOLO(model_path)
            print(f"✅ 角点检测模型加载成功: {model_path}")
            return True
        except Exception as e:
            print(f"❌ 模型加载失败: {str(e)}")
            return False
    
    def detect_corners(self, image):
        """
        使用YOLOv8模型检测光伏板角点
        :param image: 输入图像
        :return: 检测到的角点坐标 (顺序: 左下, 右下, 右上, 左上, 中心)
        """
        if self.corner_model is None:
            print("错误：未加载角点检测模型")
            return None
        
        # 进行推理
        results = self.corner_model(image)
        
        # 提取关键点
        keypoints = []
        for result in results:
            if result.keypoints is not None:
                for kp in result.keypoints.xy[0]:
                    keypoints.append([int(kp[0]), int(kp[1])])
        
        if len(keypoints) < 4:
            print(f"❌ 只检测到 {len(keypoints)} 个角点，需要至少4个")
            return None
        
        # 确保我们有5个点（4个角点+1个中心点）
        if len(keypoints) == 4:
            # 计算中心点
            center_x = sum([p[0] for p in keypoints]) / 4
            center_y = sum([p[1] for p in keypoints]) / 4
            keypoints.append([center_x, center_y])
        
        # 转换为numpy数组
        points = np.array(keypoints, dtype=np.float32)
        
        # 确保点顺序正确（左下→右下→右上→左上→中心）
        # 这里假设模型输出顺序正确，实际应用中可能需要排序
        return points
    
    def detect_panels(self, image, max_panels=6, confidence=0.25):
        """每个目标单独返回四个角点；保持训练数据的关键点顺序。"""
        if self.corner_model is None:
            return []
        panels = []
        results = self.corner_model(image, verbose=False)
        for result in results:
            if result.keypoints is None:
                continue
            points = result.keypoints.xy.cpu().numpy()
            scores = result.keypoints.conf
            scores = scores.cpu().numpy() if scores is not None else None
            boxes = result.boxes
            box_scores = boxes.conf.cpu().numpy() if boxes is not None else None
            for index, corners in enumerate(points):
                if len(corners) < 4:
                    continue
                # xy 可能是从 xyz 数据切出的非连续视图；OpenCV 要求连续点数组。
                corners = np.ascontiguousarray(corners[:4], dtype=np.float32)
                if corners.shape != (4, 2):
                    continue
                score = float(box_scores[index]) if box_scores is not None else 1.0
                if score < confidence or not np.isfinite(corners).all():
                    continue
                if scores is not None and np.any(scores[index, :4] < confidence):
                    continue
                if np.any(np.all(corners == 0, axis=1)):
                    continue
                if abs(cv2.contourArea(corners)) < 1.0:
                    continue
                panels.append({'corners': corners, 'confidence': score})
        panels.sort(key=lambda panel: panel['confidence'], reverse=True)
        panels = panels[:max_panels]
        panels.sort(key=lambda panel: float(panel['corners'][:, 0].mean()))
        return panels

    def estimate_panel_pose(self, corners):
        """仅使用真实的四个角点，避免透视下算术中心引入位姿误差。"""
        if self.camera_matrix is None or self.dist_coeffs is None:
            return None, None
        corners = np.ascontiguousarray(corners, dtype=np.float32)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            return None, None
        try:
            success, rvec, tvec = cv2.solvePnP(
                self.object_points_3d[:4], corners,
                self.camera_matrix, self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None, None
        if not success or not np.isfinite(tvec).all() or tvec[2, 0] <= 0:
            return None, None
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        return rotation_matrix, tvec

    def estimate_pose(self, image_points_2d):
        """
        使用PNP算法估计位姿
        :param image_points_2d: 图像中的2D点坐标
        :return: 旋转矩阵, 平移向量
        """
        if len(image_points_2d) != 5:
            print(f"错误：需要5个2D点进行位姿估计，当前 {len(image_points_2d)} 个")
            return None, None
        
        # 使用solvePnP进行位姿估计
        success, rvec, tvec = cv2.solvePnP(
            self.object_points_3d, 
            image_points_2d, 
            self.camera_matrix, 
            self.dist_coeffs
        )
        
        if success:
            # 将旋转向量转换为旋转矩阵
            rotation_matrix, _ = cv2.Rodrigues(rvec)
            return rotation_matrix, tvec
        else:
            print("位姿估计失败")
            return None, None
    
    def calculate_pose_parameters(self, rotation_matrix, tvec):
        """
        计算具体的位姿参数
        :return: 包含位姿参数的字典
        """
        # 位置（相对于相机）
        position = tvec.flatten()
        
        # 计算欧拉角
        # 从旋转矩阵提取欧拉角
        sy = np.sqrt(rotation_matrix[0,0]**2 + rotation_matrix[1,0]**2)
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(rotation_matrix[2,1], rotation_matrix[2,2])
            y = np.arctan2(-rotation_matrix[2,0], sy)
            z = np.arctan2(rotation_matrix[1,0], rotation_matrix[0,0])
        else:
            x = np.arctan2(-rotation_matrix[1,2], rotation_matrix[1,1])
            y = np.arctan2(-rotation_matrix[2,0], sy)
            z = 0
        
        # 转换为角度
        pitch = np.degrees(x)   # 俯仰角
        yaw = np.degrees(y)     # 偏航角
        roll = np.degrees(z)    # 滚转角
        
        # 计算距离
        distance = np.sqrt(position[0]**2 + position[1]**2 + position[2]**2)
        
        return {
            'position': position.tolist(),
            'distance': float(distance),
            'pitch_angle': float(pitch),
            'yaw_angle': float(yaw),
            'roll_angle': float(roll)
        }
    
    def visualize_results(self, image, image_points_2d, rotation_matrix, tvec):
        """
        可视化位姿估计结果
        :return: 带标注的图像
        """
        # 绘制检测到的角点
        point_names = ["左下角", "右下角", "右上角", "左上角", "中心点"]
        for i, point in enumerate(image_points_2d):
            color = (0, 255, 0) if i < 4 else (0, 0, 255)  # 角点绿色，中心点红色
            cv2.circle(image, tuple(point.astype(int)), 8, color, -1)
            cv2.putText(image, f"{i+1}:{point_names[i]}", 
                       (int(point[0]) + 10, int(point[1]) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 绘制3D坐标轴
        axis_length = 0.2  # 坐标轴长度（米）
        axis_points_3d = np.array([
            [0, 0, 0],           # 原点
            [axis_length, 0, 0], # X轴
            [0, axis_length, 0], # Y轴
            [0, 0, -axis_length] # Z轴
        ], dtype=np.float32)
        
        # 将3D坐标轴点投影到图像平面
        axis_points_2d, _ = cv2.projectPoints(
            axis_points_3d, rotation_matrix, tvec, 
            self.camera_matrix, self.dist_coeffs
        )
        
        axis_points_2d = axis_points_2d.reshape(-1, 2)
        
        # 绘制坐标轴
        origin = (int(axis_points_2d[0][0]), int(axis_points_2d[0][1]))
        x_axis = (int(axis_points_2d[1][0]), int(axis_points_2d[1][1]))
        y_axis = (int(axis_points_2d[2][0]), int(axis_points_2d[2][1]))
        z_axis = (int(axis_points_2d[3][0]), int(axis_points_2d[3][1]))
        
        # 确保坐标在图像范围内
        h, w = image.shape[:2]
        origin = (max(0, min(origin[0], w-1)), max(0, min(origin[1], h-1)))
        x_axis = (max(0, min(x_axis[0], w-1)), max(0, min(x_axis[1], h-1)))
        y_axis = (max(0, min(y_axis[0], w-1)), max(0, min(y_axis[1], h-1)))
        z_axis = (max(0, min(z_axis[0], w-1)), max(0, min(z_axis[1], h-1)))
        
        # 绘制坐标轴
        try:
            cv2.arrowedLine(image, origin, x_axis, (0, 0, 255), 3)  # X轴 - 红色
            cv2.arrowedLine(image, origin, y_axis, (0, 255, 0), 3)  # Y轴 - 绿色
            cv2.arrowedLine(image, origin, z_axis, (255, 0, 0), 3)  # Z轴 - 蓝色
        except Exception as e:
            print(f"绘制坐标轴时出错: {e}")
        
        # 添加文字说明
        params = self.calculate_pose_parameters(rotation_matrix, tvec)
        
        cv2.putText(image, f"距离: {params['distance']:.2f}m", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(image, f"俯仰角: {params['pitch_angle']:.1f}°", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(image, f"偏航角: {params['yaw_angle']:.1f}°", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return image, params

def main():
    # 初始化位姿估计器
    estimator = SolarPanelPoseEstimator(panel_length=0.35, panel_width=0.24, panel_height=0.015)
    
    # 相机标定
    if not estimator.calibrate_camera('st', chessboard_size=(8, 5), square_size=0.025):
        print("请检查标定图片路径和参数")
        return
    
    # 加载角点检测模型
    if not estimator.load_corner_model('best.pt'):
        print("请检查模型文件路径")
        return
    
    # 测试图像路径 - 请替换为实际图像路径
    test_image_path = 'test/images/your_test_image.jpg'
    if not os.path.exists(test_image_path):
        print(f"测试图像不存在: {test_image_path}")
        return
    
    # 加载测试图像
    image = cv2.imread(test_image_path)
    if image is None:
        print("无法加载测试图像")
        return
    
    # 检测角点
    corners = estimator.detect_corners(image)
    if corners is None:
        print("角点检测失败")
        return
    
    # 进行位姿估计
    rotation_matrix, tvec = estimator.estimate_pose(corners)
    if rotation_matrix is None:
        print("位姿估计失败")
        return
    
    # 可视化结果
    result_image, params = estimator.visualize_results(image.copy(), corners, rotation_matrix, tvec)
    
    # 显示结果
    cv2.imshow('光伏板位姿估计结果', result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # 打印位姿参数
    print("\n位姿估计结果:")
    print(f"位置 (X, Y, Z): {params['position']}")
    print(f"距离: {params['distance']:.2f}m")
    print(f"俯仰角: {params['pitch_angle']:.1f}°")
    print(f"偏航角: {params['yaw_angle']:.1f}°")
    print(f"滚转角: {params['roll_angle']:.1f}°")

if __name__ == "__main__":
    main()
