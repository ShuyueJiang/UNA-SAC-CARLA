import argparse
from pathlib import Path

import carla
import numpy as np
import gym
from gym import spaces
import time
import cv2
import random
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
from collections import deque
import os
import math
import matplotlib.pyplot as plt

# 确保中文显示正常
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 强制使用CUDA（如果可用）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 指定使用第一个GPU

# 背景车辆规格
BACKGROUND_VEHICLE_SPECS = [
    {
        "model": "vehicle.tesla.model3",
        "max_rpm": 6000,
        "target_speed": 30.0  # km/h
    },
    {
        "model": "vehicle.mercedes.sprinter",
        "max_rpm": 4000,
        "target_speed": 25.0  # km/h
    },
    {
        "model": "vehicle.toyota.prius",
        "max_rpm": 5000,
        "target_speed": 32.0  # km/h
    },
    {
        "model": "vehicle.ford.mustang",
        "max_rpm": 7000,
        "target_speed": 35.0  # km/h
    },
    {
        "model": "vehicle.tesla.model3",
        "max_rpm": 6000,
        "target_speed": 40.0  # km/h
    },
    {
        "model": "vehicle.toyota.prius",
        "max_rpm": 5000,
        "target_speed": 40.0  # km/h
    },
    {
        "model": "vehicle.mercedes.sprinter",
        "max_rpm": 4000,
        "target_speed": 40.0  # km/h
    },
    {
        "model": "vehicle.tesla.model3",
        "max_rpm": 6000,
        "target_speed": 40.0  # km/h
    }
]

class CarlaLaneKeepingEnv(gym.Env):
    def __init__(self):
        super(CarlaLaneKeepingEnv, self).__init__()

        # 连接到CARLA服务器
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(20.0)  # 延长超时时间至20秒
        self.world = self.client.load_world('Town05')
        self.blueprint_library = self.world.get_blueprint_library()
        self.map = self.world.get_map()

        # 获取地图所有生成点
        self.all_spawn_points = self.map.get_spawn_points()

        # 固定被测试车辆的生成位置
        self.fixed_spawn_point = self.all_spawn_points[300]
        self.fixed_spawn_point.location.z += 0.3  # 稍微调整高度

        # 背景车辆位置 (x, y)
        self.background_vehicle_positions = [
           (152, 110),    # 特斯拉位置
           (155.64, 74),  # 货车位置
           (155, 58),     # SUV位置
           (107, 139),     # 小型车位置
           (151, 35),    # 对向-运动轿车
           (151, 30),   # 对向-皮卡
           (133, 0),     # 对向-公交车
           (151, -2)      # 对向-公交车
        ]

        # 设置天气
        weather = carla.WeatherParameters(
            cloudiness=0.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wind_intensity=0.0,
            sun_azimuth_angle=90.0,
            sun_altitude_angle=70.0
        )
        self.world.set_weather(weather)

        # 动作空间: [转向, 油门]
        self.action_space = spaces.Box(
            low=np.array([-0.2, 0.0], dtype=np.float32),
            high=np.array([0.2, 0.9], dtype=np.float32),
            dtype=np.float32
        )

        # 观测空间（最近车距固定为50m，不受背景车影响）
        self.observation_space = spaces.Box(
            low=np.array([-2.0, -30.0, 0.0, 0.0, -2.0, -2.0, 50.0], dtype=np.float32),
            high=np.array([2.0, 30.0, 60.0, 360.0, 2.0, 2.0, 50.0], dtype=np.float32),
            dtype=np.float32
        )

        # 初始化核心变量
        self.vehicle = None
        self.background_vehicles = []  # 背景车辆列表
        self.actor_list = []  # 存储所有演员
        self.camera = None
        self.camera_image = None
        self.speed = 0.0
        self.steering = 0.0
        self.prev_steering = 0.0
        self.lane_width = 0.0
        self.initial_yaw = 0.0
        self.episode_counter = 0
        self.total_steps = 0
        self.max_steps_per_episode = 1500
        self.episode_reward = 0
        self.target_speed = 35.0  # 目标车速35km/h
        self.speed_tolerance = 2.0  # 速度容忍范围±2km/h
        self.speed_buffer = []  # 平滑车速用
        self.cruise_control_active = False  # 巡航控制开关
        self.acceleration_boost = 1.3  # 加速阶段倍率

        # 车辆生成验证变量
        self.spawn_attempts = 0
        self.spawn_max_attempts = 20
        self.vehicle_spawned = False
        self.spawn_stabilization_steps = 30  # 生成后稳定步数
        self.current_stabilization_step = 0
        self.velocity_check_window = deque(maxlen=5)  # 速度验证窗口

        # 背景车辆控制变量
        self.background_vehicles_started = False  # 背景车是否已开始行驶
        self.background_start_delay = 10  # 背景车启动延迟（测试车辆启动后的步数）
        self.min_test_speed_to_start_background = 5.0  # 启动背景车的最小测试车速(km/h)

        # 中文显示相关
        self.font = self._get_chinese_font()

        # 创建显示窗口
        cv2.namedWindow('车道保持状态', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('车道保持状态', 600, 450)
        cv2.namedWindow('驾驶员视角', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('驾驶员视角', 640, 360)

        # 初始化环境
        self.reset()

    def _get_chinese_font(self):
        """获取支持中文的字体，适配多系统"""
        font_paths = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Linux
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",           # 文泉驿正黑
            "/System/Library/Fonts/PingFang.ttc",                     # macOS 苹方
            "C:/Windows/Fonts/simhei.ttf",                            # Windows 黑体
            "C:/Windows/Fonts/msyh.ttc"                               # Windows 微软雅黑
        ]

        for path in font_paths:
            try:
                return ImageFont.truetype(path, 14)
            except:
                continue

        print("警告: 未找到支持中文的字体，尝试使用默认字体")
        return ImageFont.load_default()

    def cv2_add_chinese_text(self, img, text, position, font, color=(0, 0, 0)):
        """在OpenCV图像上添加中文文本"""
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        draw.text(position, text, font=font, fill=color)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def reset(self):
        # 销毁所有历史演员
        for actor in self.actor_list:
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception as e:
                print(f"销毁演员时出错: {e}")

        # 重置核心变量
        self.actor_list = []
        self.background_vehicles = []
        self.camera_image = None
        self.prev_steering = 0.0
        self.episode_reward = 0
        self.speed_buffer = []
        self.velocity_check_window.clear()
        self.cruise_control_active = False
        self.vehicle_spawned = False
        self.current_stabilization_step = 0
        self.background_vehicles_started = False

        # 生成背景车辆（初始静止）
        self._spawn_background_vehicles()

        # 生成测试车辆
        self.vehicle = self._spawn_vehicle()
        if self.vehicle is None:
            print("无法生成测试车辆，尝试重新连接CARLA服务器...")
            self.client = carla.Client('localhost', 2000)
            self.client.set_timeout(20.0)
            self.world = self.client.get_world()
            self.vehicle = self._spawn_vehicle()

        if self.vehicle is None:
            raise RuntimeError("多次尝试后仍无法生成车辆，请检查CARLA服务器状态")

        # 安装前置摄像头
        self._setup_camera()

        # 等待摄像头初始化
        camera_wait_counter = 0
        while self.camera_image is None and camera_wait_counter < 50:
            time.sleep(0.1)
            camera_wait_counter += 1

        if self.camera_image is None:
            print("警告: 未能获取摄像头图像，可能影响观测显示")

        # 初始化车道和车辆状态
        self.initial_yaw = self.vehicle.get_transform().rotation.yaw
        self.speed = 0.0
        self.steering = 0.0
        waypoint = self.map.get_waypoint(self.vehicle.get_location())
        self.lane_width = waypoint.lane_width

        # 回合计数+1
        self.episode_counter += 1

        return self._get_observation()

    def _spawn_background_vehicles(self):
        """生成背景车辆，初始静止"""
        for i, (x, y) in enumerate(self.background_vehicle_positions):
            try:
                # 获取车辆规格
                spec = BACKGROUND_VEHICLE_SPECS[i]

                # 选择对应的车辆蓝图
                vehicle_bp = self.blueprint_library.filter(spec["model"])[0]

                # 设置随机颜色
                if vehicle_bp.has_attribute('color'):
                    color = random.choice(vehicle_bp.get_attribute('color').recommended_values)
                    vehicle_bp.set_attribute('color', color)

                # 创建车辆位置变换
                transform = carla.Transform()
                transform.location.x = x
                transform.location.y = y
                transform.location.z = 0.5  # 稍微抬高避免与地面碰撞

                # 获取该位置的路点，使车辆方向与道路一致
                waypoint = self.map.get_waypoint(carla.Location(x=x, y=y, z=0.5))
                if waypoint:
                    transform.rotation = waypoint.transform.rotation
                else:
                    transform.rotation.yaw = 0

                # 生成车辆
                vehicle = self.world.spawn_actor(vehicle_bp, transform)
                self.background_vehicles.append({
                    "vehicle": vehicle,
                    "spec": spec,
                    "transform": transform
                })
                self.actor_list.append(vehicle)

                # 初始设置为静止
                vehicle.set_autopilot(False)
                control = carla.VehicleControl()
                control.throttle = 0.0
                control.brake = 1.0  # 施加刹车使其保持静止
                vehicle.apply_control(control)

                # 设置物理参数
                physics_control = vehicle.get_physics_control()
                physics_control.max_rpm = spec["max_rpm"]
                vehicle.apply_physics_control(physics_control)

                print(f"成功生成背景车辆 {i+1}/{len(self.background_vehicle_positions)}: {spec['model']}")

            except Exception as e:
                print(f"生成背景车辆 {i+1} 失败: {e}")

    def _start_background_vehicles(self):
        """启动背景车辆的自动驾驶，但设置为与测试车无碰撞"""
        if self.background_vehicles_started:
            return

        print("\n启动背景车辆自动驾驶...")
        tm = self.client.get_trafficmanager(8000)

        for idx, bgv in enumerate(self.background_vehicles):
            vehicle = bgv["vehicle"]
            spec = bgv["spec"]

            try:
                # 设置背景车与测试车之间无碰撞
                if self.vehicle is not None:
                    tm.ignore_lights_percentage(vehicle, 100)
                    tm.collision_detection(vehicle, self.vehicle, False)  # 禁用背景车与测试车的碰撞检测
                    tm.auto_lane_change(vehicle, False)  # 禁用自动换道，避免主动靠近

                # 设置自动驾驶
                vehicle.set_autopilot(True, tm.get_port())

                # 控制背景车速度
                tm.vehicle_percentage_speed_difference(vehicle,
                    100 - (spec["target_speed"] / 50 * 100))  # 50km/h是默认最大速度

                print(f"已启动 {spec['model']} 自动驾驶，目标速度: {spec['target_speed']} km/h")
            except Exception as e:
                print(f"启动背景车辆 {idx+1} 自动驾驶失败: {e}")

        self.background_vehicles_started = True

    def _spawn_vehicle(self):
        """在固定位置生成红色测试车辆（特斯拉Model3）"""
        vehicle_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
        vehicle_bp.set_attribute('color', '255,0,0')  # 红色标记

        self.spawn_attempts = 0
        while self.spawn_attempts < self.spawn_max_attempts:
            self.spawn_attempts += 1
            try:
                vehicle = self.world.spawn_actor(vehicle_bp, self.fixed_spawn_point)
                self.actor_list.append(vehicle)

                if self._validate_vehicle_spawn(vehicle):
                    self.vehicle_spawned = True
                    print(f"测试车辆在第 {self.spawn_attempts} 次尝试后成功生成")
                    return vehicle
                else:
                    print("车辆生成验证失败，销毁并重试...")
                    vehicle.destroy()
                    if vehicle in self.actor_list:
                        self.actor_list.remove(vehicle)
            except Exception as e:
                print(f"生成车辆失败 (尝试 {self.spawn_attempts}/{self.spawn_max_attempts}): {e}")
                time.sleep(0.5)

        print(f"超过最大尝试次数 ({self.spawn_max_attempts})，无法生成测试车辆")
        return None

    def _validate_vehicle_spawn(self, vehicle):
        """验证车辆是否存活且可正常获取状态"""
        try:
            if not vehicle.is_alive:
                return False
            vehicle.get_location()
            vehicle.get_velocity()
            time.sleep(0.2)
            return vehicle.is_alive
        except Exception as e:
            print(f"车辆验证失败: {e}")
            return False

    def _setup_camera(self):
        """在测试车辆上安装前置RGB摄像头"""
        camera_bp = self.blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '320')
        camera_bp.set_attribute('image_size_y', '180')
        camera_bp.set_attribute('fov', '80')
        camera_bp.set_attribute('sensor_tick', '0.1')  # 10Hz采样

        camera_transform = carla.Transform(
            carla.Location(x=1.5, z=2.4),
            carla.Rotation(pitch=-10)
        )
        self.camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
        self.actor_list.append(self.camera)

        self.camera.listen(lambda image: self._process_camera_image(image))

    def _process_camera_image(self, image):
        """将摄像头原始数据转换为OpenCV格式"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            self.camera_image = np.reshape(array, (image.height, image.width, 4))[:, :, :3]
        except Exception as e:
            print(f"处理摄像头图像出错: {e}")
            self.camera_image = None

    def _get_closest_vehicle_distance(self):
        """固定返回50m，忽略背景车的影响"""
        return 50.0

    def _get_observation(self):
        """获取7维观测向量，不受背景车影响"""
        if not self.vehicle_spawned or self.vehicle is None:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)

        try:
            if not self.vehicle.is_alive:
                print("测试车辆已消失，标记为未生成")
                self.vehicle_spawned = False
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)

            # 获取车辆位置和姿态
            transform = self.vehicle.get_transform()
            location = transform.location
            rotation = transform.rotation

            # 计算当前车速（m/s转km/h）并平滑
            velocity = self.vehicle.get_velocity()
            current_speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2) * 3.6

            # 稳定期内过滤异常速度
            self.velocity_check_window.append(current_speed)
            if self.current_stabilization_step < self.spawn_stabilization_steps:
                if current_speed > 15:  # 稳定期车速不超过15km/h
                    current_speed = min(current_speed, 15)
                    print(f"稳定期异常速度修正: {current_speed:.1f} km/h")
                self.current_stabilization_step += 1

            # 用滑动窗口平滑车速
            self.speed_buffer.append(current_speed)
            if len(self.speed_buffer) > 5:
                self.speed_buffer.pop(0)
            self.speed = np.mean(self.speed_buffer)

            # 达到目标速度后激活巡航控制
            if (not self.cruise_control_active and
                self.current_stabilization_step >= self.spawn_stabilization_steps and
                self.speed >= self.target_speed - self.speed_tolerance):
                self.cruise_control_active = True
                print(f"达到目标速度 {self.target_speed} km/h，激活巡航控制")

            # 获取当前车道和前瞻路点
            waypoint = self.map.get_waypoint(location)
            future_waypoints = []
            try:
                future_waypoints.append(waypoint.next(5)[0])  # 5m前瞻
                future_waypoints.append(waypoint.next(10)[0]) # 10m前瞻
            except:
                future_waypoints = [waypoint, waypoint]

            # 1. 计算与车道中心的距离（横向偏差）
            lane_dir = waypoint.transform.get_forward_vector()
            perpendicular = carla.Vector3D(-lane_dir.y, lane_dir.x, 0.0).make_unit_vector()
            to_center = waypoint.transform.location - location
            distance_from_center = to_center.dot(perpendicular)

            # 2. 计算方向偏差
            direction_diff = rotation.yaw - waypoint.transform.rotation.yaw
            direction_diff = (direction_diff + 180) % 360 - 180  # 归一到[-180, 180]
            direction_diff = np.clip(direction_diff, -30, 30)

            # 3. 车辆当前航向角
            vehicle_heading = rotation.yaw

            # 4. 前瞻车道偏差（5m和10m）
            future_dists = []
            for fw in future_waypoints:
                fw_dir = fw.transform.get_forward_vector()
                fw_perp = carla.Vector3D(-fw_dir.y, fw_dir.x, 0.0).make_unit_vector()
                fw_to_center = fw.transform.location - location
                future_dists.append(fw_to_center.dot(fw_perp))

            # 5. 最近车辆距离（固定50m）
            closest_vehicle_dist = self._get_closest_vehicle_distance()

            # 组装观测向量
            return np.array([
                distance_from_center,
                direction_diff,
                self.speed,
                vehicle_heading,
                future_dists[0],
                future_dists[1],
                closest_vehicle_dist
            ], dtype=np.float32)

        except Exception as e:
            print(f"获取观测出错: {e}")
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)

    def _calculate_reward(self, observation):
        """计算奖励函数，不受背景车影响"""
        distance_from_center, direction_diff, speed, heading, future_dist1, future_dist2, _ = observation

        if not self.vehicle_spawned:
            return 0.0

        # 稳定期内降低速度相关奖励权重
        if self.current_stabilization_step < self.spawn_stabilization_steps:
            speed_weight = 0.2
        else:
            speed_weight = 0.4

        # 1. 车道中心保持奖励（占比30%）
        max_dist = self.lane_width / 2
        normalized_dist = abs(distance_from_center) / max_dist
        lane_reward = 1.0 - (normalized_dist ** 2)
        lane_reward = max(0.0, lane_reward) * 0.3

        # 2. 方向保持奖励（占比20%）
        normalized_dir = abs(direction_diff) / 30.0
        direction_reward = 1.0 - normalized_dir
        direction_reward = max(0.0, direction_reward) * 0.2

        # 3. 速度保持奖励（占比40%/20%）
        speed_error = abs(speed - self.target_speed)

        if not self.cruise_control_active:
            # 加速阶段：奖励快速加速
            progress = min(speed / self.target_speed, 1.0)
            speed_reward = (3 * progress - progress**2) * speed_weight
        else:
            # 巡航阶段：奖励维持在目标速度
            if speed_error <= self.speed_tolerance:
                speed_reward = speed_weight
            else:
                speed_reward = max(0.0, (self.speed_tolerance / speed_error) * 0.3)

        # 4. 前方车道预测奖励（占比5%）
        future_reward = 0.0
        for fdist in [future_dist1, future_dist2]:
            future_norm = abs(fdist) / max_dist
            future_reward += (1.0 - future_norm)
        future_reward = (future_reward / 2.0) * 0.05

        # 5. 转向平滑奖励（占比15%）
        steering_change = abs(self.steering - self.prev_steering)
        smooth_reward = 1.0 - (steering_change / 0.1) **2
        smooth_reward = max(0.0, smooth_reward) * 0.15

        # 6. 加速阶段的额外奖励
        acceleration_reward = 0.0
        if (not self.cruise_control_active and
            len(self.speed_buffer) > 1 and
            self.current_stabilization_step >= self.spawn_stabilization_steps):
            acceleration = self.speed - self.speed_buffer[-2]
            if 0 < acceleration < 2.0:  # 适度加速奖励
                acceleration_reward = min(acceleration * 0.15, 0.2)

        # 7. 基于方向偏差的转向奖励
        steering_reward = 0.0
        if (direction_diff > 2 and self.steering > 0) or (direction_diff < -2 and self.steering < 0):
            steering_reward = 0.1 * min(abs(direction_diff) / 10, 1.0)
        elif abs(direction_diff) < 2 and abs(self.steering) < 0.05:
            steering_reward = 0.15

        # 总奖励
        total_reward = lane_reward + direction_reward + speed_reward + future_reward + smooth_reward + acceleration_reward + steering_reward

        # 惩罚机制
        if steering_change > 0.1:
            if steering_change > 0.2:
                total_reward -= 1.5
            elif steering_change > 0.15:
                total_reward -= 1.0
            else:
                total_reward -= 0.5

        if abs(direction_diff) < 3 and abs(self.steering) > 0.1:
            total_reward -= 0.8

        if (direction_diff > 5 and self.steering < 0) or (direction_diff < -5 and self.steering > 0):
            total_reward -= 1.2

        if abs(distance_from_center) > max_dist * 0.7:
            penalty = (abs(distance_from_center) - max_dist * 0.7) * 3.0
            total_reward -= penalty

        if abs(distance_from_center) > max_dist:
            total_reward -= 10.0

        if abs(direction_diff) > 25:
            total_reward -= 1.0

        if not self.cruise_control_active:
            expected_speed = min(self.target_speed, (self.total_steps % self.max_steps_per_episode) * 0.2)
            if speed < expected_speed - 6:
                total_reward -= (expected_speed - speed) * 0.02
        else:
            if speed_error > self.speed_tolerance * 2:
                total_reward -= speed_error * 0.1

        if self.current_stabilization_step >= self.spawn_stabilization_steps and speed > 45:
            total_reward -= 5.0 + (speed - 45) * 1.0

        # 碰撞惩罚（只考虑静态物体）
        if self._check_collision():
            total_reward -= 20.0

        return total_reward

    def _check_collision(self):
        """检查与静态物体的碰撞，忽略背景车"""
        if not self.vehicle_spawned or self.vehicle is None:
            return False

        try:
            ego_location = self.vehicle.get_location()

            # 只检查与静态物体的碰撞
            for actor in self.world.get_actors().filter('*static*'):
                if ego_location.distance(actor.get_location()) < 1.2:
                    return True

            return False
        except Exception as e:
            print(f"碰撞检测出错: {e}")
            return False

    def _is_done(self, observation):
        """判断回合是否结束，不受背景车影响"""
        if not self.vehicle_spawned:
            print("车辆未正确生成，结束当前回合")
            return True

        distance_from_center = observation[0]
        speed = observation[2]
        max_dist = self.lane_width / 2

        # 严重偏离车道
        if abs(distance_from_center) > max_dist * 1.5:
            return True

        # 碰撞静态物体
        if self._check_collision():
            return True

        # 严重超速
        if self.current_stabilization_step >= self.spawn_stabilization_steps and speed > 50:
            return True

        # 达到最大步数
        current_step = self.total_steps % self.max_steps_per_episode
        if current_step >= self.max_steps_per_episode - 1:
            return True

        return False

    def _display_status(self, observation, reward, done):
        """显示车辆状态和观测信息"""
        distance_from_center, direction_diff, speed, heading, future_dist1, future_dist2, closest_vehicle_dist = observation

        # 创建状态窗口图像
        status_img = np.ones((450, 600, 3), dtype=np.uint8) * 240
        half_width = self.lane_width / 2 if self.lane_width > 0 else 1.0

        # 显示车辆状态信息
        vehicle_status = "已生成" if self.vehicle_spawned else "未生成"
        stabilization_status = f"稳定中 ({self.current_stabilization_step}/{self.spawn_stabilization_steps})" if self.current_stabilization_step < self.spawn_stabilization_steps else "已稳定"
        cruise_status = "已激活" if self.cruise_control_active else "加速中..."

        # 背景车状态显示
        if self.background_vehicles_started:
            background_status = "已启动"
        else:
            if self.speed < self.min_test_speed_to_start_background:
                background_status = f"等待测试车行驶 (当前速度: {self.speed:.1f}km/h，需达到 {self.min_test_speed_to_start_background}km/h)"
            else:
                background_status = f"等待启动延迟 ({self.background_start_delay - min(self.current_stabilization_step, self.background_start_delay)}步)"

        status_texts = [
            f"车辆状态: {vehicle_status}",
            f"系统状态: {stabilization_status}",
            f"背景车辆数: {len(self.background_vehicles)}/{len(self.background_vehicle_positions)}",
            f"背景车状态: {background_status}",
            f"与车道中心距离: {distance_from_center:.2f} m (车道半宽: {half_width:.2f}m)",
            f"方向偏差: {direction_diff:.1f} 度",
            f"车辆速度: {speed:.1f} km/h (目标: {self.target_speed} km/h)",
            f"巡航控制: {cruise_status}",
            f"当前转向角: {self.steering:.3f}",
            f"转向变化: {abs(self.steering - self.prev_steering):.3f}",
            f"回合数: {self.episode_counter}, 总步数: {self.total_steps}",
            f"当前奖励: {reward:.2f}",
            f"回合总奖励: {self.episode_reward:.2f}",
            f"状态: {'已结束' if done else '正常行驶'}"
        ]

        # 添加中文文本
        y_pos = 30
        for text in status_texts:
            if text:
                status_img = self.cv2_add_chinese_text(
                    status_img,
                    text,
                    (50, y_pos),
                    self.font
                )
                y_pos += 30

        # 绘制车道指示器
        left_bound = int(300 - half_width * 50)
        right_bound = int(300 + half_width * 50)
        cv2.line(status_img, (300, 380), (300, 440), (0, 255, 0), 2)
        cv2.line(status_img, (left_bound, 380), (left_bound, 440), (0, 255, 0), 1)
        cv2.line(status_img, (right_bound, 380), (right_bound, 440), (0, 255, 0), 1)

        indicator_x = int(300 + distance_from_center * 50)
        indicator_x = np.clip(indicator_x, 50, 550)

        if abs(distance_from_center) < half_width * 0.3:
            color = (0, 255, 0)
        elif abs(distance_from_center) < half_width * 0.7:
            color = (0, 255, 255)
        else:
            color = (0, 0, 255)

        cv2.circle(status_img, (indicator_x, 410), 10, color, -1)

        # 绘制速度指示器
        speed_ratio = min(speed / 50, 1.0)
        speed_bar_length = int(300 * speed_ratio)
        cv2.rectangle(status_img, (150, 320), (150 + speed_bar_length, 340),
                     (0, 255, 0) if abs(speed - self.target_speed) <= self.speed_tolerance else
                     (0, 255, 255) if speed < self.target_speed else (0, 0, 255), -1)
        cv2.rectangle(status_img, (150, 320), (450, 340), (0, 0, 0), 2)

        # 标记目标速度位置
        target_speed_pos = int(150 + (self.target_speed / 50) * 300)
        cv2.line(status_img, (target_speed_pos, 310), (target_speed_pos, 350), (255, 0, 0), 2)

        status_img = self.cv2_add_chinese_text(
            status_img, f"速度控制", (150, 290), self.font
        )

        # 显示状态窗口和摄像头图像
        cv2.imshow('车道保持状态', status_img)
        if self.camera_image is not None:
            cv2.imshow('驾驶员视角', self.camera_image)
        cv2.waitKey(1)

    def step(self, action):
        """执行一步环境交互"""
        if not self.vehicle_spawned or self.vehicle is None:
            observation = self._get_observation()
            return observation, 0.0, True, {}

        try:
            # 关键修改：仅当测试车已行驶（速度达标）且经过启动延迟后，才启动背景车
            if (not self.background_vehicles_started and
                self.current_stabilization_step >= self.background_start_delay and
                self.speed >= self.min_test_speed_to_start_background):  # 新增速度判断条件
                self._start_background_vehicles()

            # 应用动作，添加转向平滑处理
            steer, throttle = action

            max_steer_change = 0.03
            steer = np.clip(steer, self.prev_steering - max_steer_change, self.prev_steering + max_steer_change)
            self.steering = np.clip(steer, -0.2, 0.2)

            control = carla.VehicleControl()
            control.steer = float(self.steering)
            control.brake = 0.0

            # 速度控制逻辑
            if not self.cruise_control_active:
                speed_ratio = self.speed / self.target_speed

                if speed_ratio < 0.3:
                    boosted_throttle = min(throttle * self.acceleration_boost, 1.0)
                    control.throttle = min(float(boosted_throttle), 0.7)
                elif speed_ratio < 0.6:
                    boosted_throttle = min(throttle * self.acceleration_boost * 0.8, 1.0)
                    control.throttle = min(float(boosted_throttle), 0.5)
                elif speed_ratio < 0.8:
                    boosted_throttle = min(throttle * self.acceleration_boost * 0.6, 1.0)
                    control.throttle = min(float(boosted_throttle), 0.4)
                else:
                    control.throttle = min(float(throttle), 0.2)
            else:
                speed_error = self.speed - self.target_speed

                if speed_error > self.speed_tolerance:
                    if speed_error > self.speed_tolerance * 2:
                        control.throttle = 0.0
                        control.brake = 0.15
                    else:
                        control.throttle = max(0.0, float(throttle) * 0.2)
                elif speed_error < -self.speed_tolerance:
                    control.throttle = min(0.3, float(throttle) + 0.1)
                else:
                    control.throttle = min(0.25, float(throttle) + 0.05)

            # 高速时限制转向幅度
            speed_factor = min(self.speed / 40, 1.0)
            control.steer *= (1.0 - 0.5 * speed_factor)

            self.vehicle.apply_control(control)
            self.world.tick()

            # 获取观测、奖励和完成状态
            observation = self._get_observation()
            reward = self._calculate_reward(observation)
            self.episode_reward += reward
            done = self._is_done(observation)

            # 显示状态
            self._display_status(observation, reward, done)

            # 更新计数
            self.prev_steering = self.steering
            self.total_steps += 1

            # 组装信息字典
            info = {
                'distance_from_center': observation[0],
                'direction_diff': observation[1],
                'speed': observation[2],
                'steering': self.steering,
                'cruise_control_active': self.cruise_control_active,
                'background_vehicles_started': self.background_vehicles_started,
                'vehicle_spawned': self.vehicle_spawned,
                'stabilization_step': self.current_stabilization_step,
                'episode': {
                    'r': self.episode_reward,
                    'l': self.total_steps % self.max_steps_per_episode,
                    't': time.time()
                },
                'total_steps': self.total_steps
            }

            return observation, reward, done, info

        except Exception as e:
            print(f"执行步骤时出错: {e}")
            self.vehicle_spawned = False
            observation = self._get_observation()
            return observation, -5.0, True, {'error': str(e)}

    def close(self):
        """关闭环境，清理资源"""
        cv2.destroyWindow('驾驶员视角')
        cv2.destroyWindow('车道保持状态')
        cv2.destroyAllWindows()
        for actor in self.actor_list:
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception as e:
                print(f"关闭时销毁演员出错: {e}")


# 混合高斯模型的Actor网络
class MixtureGaussianActor(nn.Module):
    def __init__(self, state_dim, action_dim, num_mixtures=5, log_std_min=-20, log_std_max=2):
        super(MixtureGaussianActor, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_mixtures = num_mixtures
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # 共享特征层
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )

        # 混合系数 (权重)
        self.mixture_weights = nn.Linear(256, num_mixtures)

        # 每个混合模型的均值和标准差
        self.means = nn.Linear(256, num_mixtures * action_dim)
        self.log_stds = nn.Linear(256, num_mixtures * action_dim)

        # 动作空间缩放参数
        self.action_scale_value = torch.tensor([0.2, 0.9])
        self.action_bias_value = torch.tensor([0.0, 0.5])
        self.action_scale = None
        self.action_bias = None

    def forward(self, state):
        if self.action_scale is None or self.action_scale.device != state.device:
            self.action_scale = self.action_scale_value.to(state.device)
            self.action_bias = self.action_bias_value.to(state.device)

        x = self.shared(state)

        # 混合系数
        mix_logits = self.mixture_weights(x)
        mix_probs = F.softmax(mix_logits, dim=1)

        # 均值和标准差
        means = self.means(x).view(-1, self.num_mixtures, self.action_dim)
        log_stds = self.log_stds(x).view(-1, self.num_mixtures, self.action_dim)
        log_stds = torch.clamp(log_stds, self.log_std_min, self.log_std_max)

        return mix_probs, means, log_stds

    def sample(self, state):
        mix_probs, means, log_stds = self.forward(state)

        # 选择混合成分
        mix_dist = Categorical(mix_probs)
        mix_idx = mix_dist.sample().unsqueeze(1).unsqueeze(2)

        # 选择对应的均值和标准差
        selected_means = torch.gather(means, 1, mix_idx.repeat(1, 1, self.action_dim)).squeeze(1)
        selected_log_stds = torch.gather(log_stds, 1, mix_idx.repeat(1, 1, self.action_dim)).squeeze(1)

        # 从选中的高斯分布中采样
        stds = torch.exp(selected_log_stds)
        normal_dist = Normal(selected_means, stds)
        x_t = normal_dist.rsample()
        action = torch.tanh(x_t)

        # 计算对数概率
        log_prob = normal_dist.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        # 加上混合分布的对数概率
        log_mix_prob = torch.gather(torch.log(mix_probs + 1e-6), 1, mix_idx.squeeze(2))
        log_prob += log_mix_prob

        # 缩放动作到实际范围
        scaled_action = action * self.action_scale + self.action_bias

        return scaled_action, log_prob

    def deterministic_action(self, state):
        """确定性动作，用于测试阶段"""
        mix_probs, means, _ = self.forward(state)

        # 选择概率最高的混合成分
        max_mix_idx = torch.argmax(mix_probs, dim=1, keepdim=True).unsqueeze(2)

        # 选择对应的均值
        selected_means = torch.gather(means, 1, max_mix_idx.repeat(1, 1, self.action_dim)).squeeze(1)
        action = torch.tanh(selected_means)

        # 缩放动作到实际范围
        scaled_action = action * self.action_scale + self.action_bias

        return scaled_action


# 评论家网络
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1架构
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        # Q2架构
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        q1 = self.q1(sa)
        q2 = self.q2(sa)
        return q1, q2


# 混合高斯SAC算法
class MixtureGaussianSAC:
    def __init__(self, state_dim, action_dim, num_mixtures=5, lr=3e-4, gamma=0.99, tau=0.005, alpha=0.1):
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha

        if not torch.cuda.is_available():
            raise RuntimeError("没有检测到可用的GPU，请确保CUDA已正确安装")

        self.device = torch.device("cuda:0")

        self.actor = MixtureGaussianActor(state_dim, action_dim, num_mixtures).to(self.device)
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

    def select_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic_action(state)
            else:
                action, _ = self.actor.sample(state)
        return action.cpu().numpy().flatten()

    def load(self, filename):
        checkpoint = torch.load(filename)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])


def main():
    parser = argparse.ArgumentParser(description="Evaluate a mixture SAC checkpoint in CARLA.")
    parser.add_argument("checkpoint", type=Path, help="Path to a trusted .pth file")
    model_path = parser.parse_args().checkpoint
    if not model_path.is_file():
        parser.error(f"Checkpoint not found: {model_path}")

    total_test_steps = 0
    total_episodes = 0
    if not torch.cuda.is_available():
        print("错误: 未检测到可用的GPU，请检查CUDA安装")
        return

    print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA版本: {torch.version.cuda}")

    try:
        env = CarlaLaneKeepingEnv()
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        agent = MixtureGaussianSAC(
            state_dim=state_dim,
            action_dim=action_dim,
            num_mixtures=5,
            lr=3e-4,
            gamma=0.99,
            tau=0.005,
            alpha=0.1
        )

        agent.load(model_path)
        print(f"成功加载模型: {model_path}")

        print("开始测试模型...")
        state = env.reset()

        max_test_episodes = 10
        max_test_steps = 5000

        while total_episodes < max_test_episodes and total_test_steps < max_test_steps:
            action = agent.select_action(state, deterministic=True)
            next_state, _, done, _ = env.step(action)
            state = next_state
            total_test_steps += 1

            if done:
                print(f"测试回合 {total_episodes + 1} 结束，步数: {total_test_steps}")
                state = env.reset()
                total_episodes += 1

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n测试被用户中断")
    finally:
        if 'env' in locals():
            env.close()
        print(f"测试结束，总步数: {total_test_steps}, 总回合数: {total_episodes}")


if __name__ == "__main__":
    main()
