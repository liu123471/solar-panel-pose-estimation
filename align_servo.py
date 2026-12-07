# -*- coding: utf-8 -*-
"""
视觉伺服对准（Visual Servoing Alignment）

流程：相机取帧 -> YOLOv8-pose 四点 -> solvePnP -> (yaw, distance)
      -> 与期望值求偏差 -> 比例控制 -> 左右履带脉宽 -> 串口 -> 履带车

设计要点
  1. 串口发数值脉宽（L1200 R1800），不发 W/A/S/D 字符。字符是定速开关量，
     伺服控制需要连续可调的转向量与前进量。
  2. 转向优先：|e_yaw| 大于门限时只原地转不走，避免边走边偏导致轨迹打圈。
  3. 死区 + 饱和 + 速率限幅，三件缺一件都会抖。
  4. 三重安全：丢帧停车、串口心跳超时停车、距离过近强制后退。
  5. 全过程记录 CSV，直接用于画对准误差收敛曲线。

用法
  空跑（不接串口，只打印命令）：
      python align_servo.py --dry-run --mock
  接真车：
      python align_servo.py --port /dev/ttyACM0
  先接车但不上电（只看命令是否合理）：
      python align_servo.py --port /dev/ttyACM0 --dry-run
"""

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------------
@dataclass
class ServoConfig:
    # 目标位姿：正对板子，距离 0.40 m
    target_distance: float = 0.40

    # 控制增益。整定原则：让 25°~30° 偏差刚好把转向打满，即 k_yaw ≈ 1/28 ≈ 0.06
    # 若调到 0.3 以上，偏差 3° 就满舵，必然左右来回摆
    k_yaw: float = 0.06           # 度 -> 转向量
    k_dist: float = 1.2           # 米 -> 前进量（0.25 m 偏差即接近限速）

    # 死区：进入即视为到位
    yaw_deadband: float = 2.0     # 度
    dist_deadband: float = 0.015  # 米

    # 转向门限：|e_yaw| 超过此值时只转不走
    yaw_gate: float = 8.0

    # 输出限幅（0~1，相对满速）
    max_turn: float = 1.0
    max_speed: float = 0.30       # 首次实验务必压到 0.2 以下

    # 单次循环内允许的输出变化量（速率限幅，抑制抖动）
    slew: float = 0.35

    # 串口
    neutral: int = 1500           # 中位脉宽
    pulse_span: int = 300         # ±300us 对应满速
    # 符号：板子在画面右侧时 yaw 为正还是负。第一次实验现场标定，取 +1 或 -1
    yaw_sign: float = 1.0

    # 安全
    min_distance: float = 0.15    # 近于此值立即停车后退
    lost_frames_stop: int = 5     # 连续丢帧数 -> 停车
    loop_hz: float = 10.0
    timeout_s: float = 90.0       # 单次对准总超时

    # 到位判定需连续满足的帧数
    done_frames: int = 3


class Phase(Enum):
    SEARCH = "SEARCH"   # 没有检测到板子，原地扫描
    ALIGN = "ALIGN"     # 正常伺服
    SETTLE = "SETTLE"   # 已进入死区，等待确认
    DONE = "DONE"
    ABORT = "ABORT"


# ----------------------------------------------------------------------------
# 串口链路
# ----------------------------------------------------------------------------
class TrackLink:
    """履带底盘串口。协议：'L1500 R1500\\n'"""

    def __init__(self, port=None, baud=115200, dry_run=False, cfg: ServoConfig = None):
        self.cfg = cfg or ServoConfig()
        self.dry_run = dry_run or not port
        self.port = port
        self.ser = None
        self.last_cmd = (self.cfg.neutral, self.cfg.neutral)
        if not self.dry_run:
            import serial  # pyserial
            self.ser = serial.Serial(port, baud, timeout=0.05)
            time.sleep(0.5)  # UNO 复位等待
            # 上电先发中位，避免上一轮残留速度
            self.send_pulse(self.cfg.neutral, self.cfg.neutral)
            self.flush()
            print("[链接] 串口已打开 %s @ %d" % (port, baud))
        else:
            print("[链接] 空跑模式（不下发串口）")

    def send_pulse(self, left: int, right: int):
        left = max(1000, min(2000, int(left)))
        right = max(1000, min(2000, int(right)))
        self.last_cmd = (left, right)
        if self.dry_run:
            return
        # 关键：必须带 flush()，否则指令可能滞留在缓冲区
        self.ser.write(("L%d R%d\n" % (left, right)).encode("ascii"))
        self.flush()

    def send_twist(self, u: float, w: float):
        """u: 前进量 [-1,1]，w: 转向量 [-1,1]（正值左转）。

        映射沿用现有手感基线：前进时 L=1200, R=1800 -> 左低右高。
        因此 L = 1500 - span*u + span*w，R = 1500 + span*u + span*w。
        """
        span = self.cfg.pulse_span
        left = self.cfg.neutral - span * u + span * w
        right = self.cfg.neutral + span * u + span * w
        self.send_pulse(round(left), round(right))

    def flush(self):
        if self.ser is not None:
            try:
                self.ser.flush()
            except Exception:
                pass

    def stop(self):
        self.send_pulse(self.cfg.neutral, self.cfg.neutral)
        self.flush()

    def close(self):
        try:
            if not self.dry_run:
                self.stop()
                time.sleep(0.1)
                self.ser.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# 控制器
# ----------------------------------------------------------------------------
@dataclass
class ServoState:
    u: float = 0.0
    w: float = 0.0
    phase: Phase = Phase.SEARCH
    done_count: int = 0
    lost_count: int = 0


class VisualServo:
    def __init__(self, cfg: ServoConfig, link: TrackLink, pose_provider, logger=None):
        self.cfg = cfg
        self.link = link
        self.pose_provider = pose_provider   # 返回 dict(yaw_angle=, distance=) 或 None
        self.state = ServoState()
        self.logger = logger
        self.t0 = time.time()

    def step(self):
        """执行一个控制周期，返回 (phase, err_yaw, err_dist)。"""
        cfg = self.cfg
        pose = self.pose_provider()

        # ---- 1. 目标丢失 ----
        if pose is None:
            self.state.lost_count += 1
            if self.state.lost_count >= cfg.lost_frames_stop:
                # 丢帧保护：停车并原地慢扫
                self.state.phase = Phase.SEARCH
                self._ramp_to(0.0, 0.25)
                return self.state.phase, None, None
            self._ramp_to(0.0, 0.0)   # 短暂丢帧先停，等下一帧
            return self.state.phase, None, None
        self.state.lost_count = 0

        err_yaw = cfg.yaw_sign * float(pose["yaw_angle"])
        err_dist = float(pose["distance"]) - cfg.target_distance

        # ---- 2. 太近，强制后退 ----
        if float(pose["distance"]) < cfg.min_distance:
            self.state.phase = Phase.ABORT
            self._ramp_to(-0.4, 0.0)
            return self.state.phase, err_yaw, err_dist

        # ---- 3. 到位判定 ----
        if abs(err_yaw) < cfg.yaw_deadband and abs(err_dist) < cfg.dist_deadband:
            self.state.done_count += 1
            if self.state.done_count >= cfg.done_frames:
                self.state.phase = Phase.DONE
                self._ramp_to(0.0, 0.0)
                self.link.stop()
                return self.state.phase, err_yaw, err_dist
            self.state.phase = Phase.SETTLE
            self._ramp_to(0.0, 0.0)
            return self.state.phase, err_yaw, err_dist
        self.state.done_count = 0

        # ---- 4. 正常伺服 ----
        self.state.phase = Phase.ALIGN
        w = cfg.k_yaw * err_yaw
        # 转向门限：偏得多就只转不走
        if abs(err_yaw) > cfg.yaw_gate:
            u = 0.0
        else:
            u = cfg.k_dist * err_dist
        # 距离已在容差内就别继续顶
        if abs(err_dist) < cfg.dist_deadband:
            u = 0.0
        self._ramp_to(u, w)
        return self.state.phase, err_yaw, err_dist

    def _ramp_to(self, u_target: float, w_target: float):
        cfg = self.cfg
        u_target = max(-1.0, min(1.0, u_target))
        w_target = max(-cfg.max_turn, min(cfg.max_turn, w_target))
        u_target = max(-cfg.max_speed, min(cfg.max_speed, u_target))
        # 速率限幅：每周期最多变化 slew
        du = max(-cfg.slew, min(cfg.slew, u_target - self.state.u))
        dw = max(-cfg.slew, min(cfg.slew, w_target - self.state.w))
        self.state.u += du
        self.state.w += dw
        self.link.send_twist(self.state.u, self.state.w)
        if self.logger:
            self.logger(self.state, self.link.last_cmd)


# ----------------------------------------------------------------------------
# 主循环
# ----------------------------------------------------------------------------
def run(cfg: ServoConfig, link: TrackLink, pose_provider, csv_path=None):
    rows = []

    def log(state: ServoState, cmd):
        rows.append({
            "t": round(time.time() - t0, 3),
            "phase": state.phase.value,
            "u": round(state.u, 3),
            "w": round(state.w, 3),
            "L": cmd[0], "R": cmd[1],
        })

    t0 = time.time()
    servo = VisualServo(cfg, link, pose_provider, logger=log)
    period = 1.0 / cfg.loop_hz
    last_print = 0.0

    try:
        while True:
            tic = time.time()
            phase, ey, ed = servo.step()

            if time.time() - tic > period:
                pass  # 推理慢于控制周期，允许跳帧
            if time.time() - last_print > 0.5:
                last_print = time.time()
                if ey is not None:
                    print("[%5.1fs] %-6s yaw_err=%+6.2f°  dist_err=%+6.3fm  u=%+.2f w=%+.2f  L=%d R=%d"
                          % (time.time() - t0, phase.value, ey, ed,
                             servo.state.u, servo.state.w, *link.last_cmd))
                else:
                    print("[%5.1fs] %-6s 目标丢失" % (time.time() - t0, phase.value))

            if phase is Phase.DONE:
                print("[完成] 用时 %.2f s" % (time.time() - t0))
                break
            if phase is Phase.ABORT:
                print("[中止] 距离过近")
                break
            if time.time() - t0 > cfg.timeout_s:
                print("[中止] 超时")
                break

            time.sleep(max(0.0, period - (time.time() - tic)))
    except KeyboardInterrupt:
        print("\n[中断] 用户停止")
    finally:
        link.stop()
        link.close()

    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["t", "phase", "u", "w", "L", "R"])
            w.writeheader()
            w.writerows(rows)
        print("[数据] 已写入 %s（%d 行）" % (csv_path, len(rows)))
    return rows


# ----------------------------------------------------------------------------
# 位姿来源
# ----------------------------------------------------------------------------
def make_real_provider(model_path, camera_index=0):
    """用现有的 SolarPanelPoseEstimator 提供位姿。"""
    sys.path.insert(0, str(PROJECT_DIR))
    import cv2
    from solar_panel_pose_estimation import SolarPanelPoseEstimator

    est = SolarPanelPoseEstimator(panel_length=0.35, panel_width=0.24, panel_height=0.015)
    if not est.calibrate_camera(str(PROJECT_DIR / "st"), chessboard_size=(8, 5), square_size=0.025):
        raise RuntimeError("相机标定失败，检查 st/ 目录")
    if not est.load_corner_model(model_path):
        raise RuntimeError("模型加载失败：%s" % model_path)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("无法打开相机 %s" % camera_index)

    def provider():
        ok, frame = cap.read()
        if not ok:
            return None
        panels = est.detect_panels(frame, 6)
        if not panels:
            return None
        # 取面积最大的一块（最近的那块）
        panel = max(panels, key=lambda p: abs(cv2.contourArea(p["corners"].astype("float32"))))
        R, t = est.estimate_panel_pose(panel["corners"])
        if R is None:
            return None
        pose = est.calculate_pose_parameters(R, t)
        pose["confidence"] = panel["confidence"]
        return pose

    provider.release = cap.release
    return provider


class MockProvider:
    """假数据：从 1.2 m 偏 18° 开始，每帧收敛一点，用来验证控制律。"""

    def __init__(self, cfg):
        self.d = 1.20
        self.yaw = 18.0

    def __call__(self):
        # 一阶惯性近似
        self.d += (-0.06 if self.d > 0.40 else 0.0)
        self.yaw *= 0.88
        if self.d < 0.40:
            self.d = 0.40
        return {"yaw_angle": self.yaw, "distance": self.d}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="如 /dev/ttyACM0 或 COM5")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--dry-run", action="store_true", help="不写串口，只打印")
    ap.add_argument("--mock", action="store_true", help="用假位姿验证控制律")
    ap.add_argument("--model", default=str(PROJECT_DIR / "best.pt"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--target", type=float, default=0.40)
    ap.add_argument("--max-speed", type=float, default=0.30)
    ap.add_argument("--yaw-sign", type=float, default=1.0)
    args = ap.parse_args()

    cfg = ServoConfig(target_distance=args.target, max_speed=args.max_speed,
                      yaw_sign=args.yaw_sign)
    link = TrackLink(args.port, args.baud, dry_run=args.dry_run, cfg=cfg)

    provider = MockProvider(cfg) if args.mock else make_real_provider(args.model, args.camera)

    out_dir = PROJECT_DIR / "recordings"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / ("servo_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))

    try:
        run(cfg, link, provider, csv_path=csv_path)
    finally:
        if hasattr(provider, "release"):
            provider.release()


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------
# Arduino 侧需要加的解析（约 20 行，粘到 loop() 里）
#
#   if (Serial.available()) {
#     String s = Serial.readStringUntil('\n');
#     int p1 = s.indexOf('L'), p2 = s.indexOf('R');
#     if (p1 >= 0 && p2 > p1) {
#       int lv = s.substring(p1 + 1, p2).toInt();      // 1000~2000
#       int rv = s.substring(p2 + 1).toInt();
#       if (lv >= 1000 && lv <= 2000) { pulse_left  = lv; }
#       if (rv >= 1000 && rv <= 2000) { pulse_right = rv; }
#       lastCmdMs = millis();
#     }
#   }
#   // 看门狗：500 ms 没收到新指令则回中位，防止断连后一直冲
#   if (millis() - lastCmdMs > 500) { pulse_left = 1500; pulse_right = 1500; }
#
# 同时保留 W/A/S/D 字符分支，遥控/键盘调试不受影响。
# ----------------------------------------------------------------------------
