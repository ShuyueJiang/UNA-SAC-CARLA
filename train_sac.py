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

class CarlaLaneKeepingEnv(gym.Env):
    def __init__(self):
        super(CarlaLaneKeepingEnv, self).__init__()

        # 连接到CARLA服务器
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(20.0)  # 延长超时时间至20秒
        self.world = self.client.load_world('Town05')
        self.blueprint_library = self.world.get_blueprint_library()

        # 获取地图所有生成点
        self.all_spawn_points = self.world.get_map().get_spawn_points()

        # 固定被训练车辆的生成位置（选择Town04的直线路段点）
        self.fixed_spawn_point = self.all_spawn_points[152]
        # 稍微调整高度避免与地面碰撞
        self.fixed_spawn_point.location.z += 0.3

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

        # 观测空间（保持原有维度）
        self.observation_space = spaces.Box(
            low=np.array([-2.0, -30.0, 0.0, 0.0, -2.0, -2.0, 50.0], dtype=np.float32),
            high=np.array([2.0, 30.0, 60.0, 360.0, 2.0, 2.0, 50.0], dtype=np.float32),
            dtype=np.float32
        )

        # 初始化变量
        self.vehicle = None
        self.actor_list = []
        self.camera = None
        self.camera_image = None
        self.speed = 0.0
        self.steering = 0.0
        self.prev_steering = 0.0
        self.lane_width = 0.0
        self.initial_yaw = 0.0
        self.consecutive_good_steps = 0
        self.episode_counter = 0
        self.total_steps = 0
        self.max_steps_per_episode = 1500
        self.episode_reward = 0
        self.other_vehicles = []
        self.pedestrians = []
        self.target_speed = 50.0
        self.speed_tolerance = 2.0
        self.speed_buffer = []
        self.cruise_control_active = False
        self.acceleration_boost = 1.5
        self.low_speed_counter = 0

        # 车辆生成与验证相关变量
        self.spawn_attempts = 0  # 记录车辆生成尝试次数
        self.spawn_max_attempts = 20  # 最大生成尝试次数
        self.vehicle_spawned = False  # 车辆是否成功生成的标志
        self.spawn_stabilization_steps = 30  # 车辆生成后的稳定步数
        self.current_stabilization_step = 0  # 当前稳定步数计数
        self.velocity_check_window = deque(maxlen=5)  # 用于验证速度的滑动窗口

        # 非本车道车辆相关（带行驶功能）
        self.offlane_vehicles = []  # 存储非本车道车辆
        self.offlane_vehicle_destinations = {}  # 存储每辆车的目的地
        self.max_offlane_vehicles = 5  # 最多5辆非本车道车辆
        self.tm = self.client.get_trafficmanager(8000)  # 交通管理器
        self.tm.set_synchronous_mode(True)  # 与世界同步
        self.tm.set_global_distance_to_leading_vehicle(4.0)  # 车距控制
        self.tm.set_hybrid_physics_mode(True)  # 启用混合物理模式提高性能
        self.tm.set_hybrid_physics_radius(50.0)  # 设置混合物理范围

        # 初始化中文字体
        self.font = self._get_chinese_font()

        # 只保留状态监控窗口
        cv2.namedWindow('车道保持状态', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('车道保持状态', 600, 450)
        # 新增驾驶员视角窗口
        cv2.namedWindow('驾驶员视角', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('驾驶员视角', 640, 360)

        # 只保留状态监控窗口
        cv2.namedWindow('车道保持状态', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('车道保持状态', 600, 450)

        # 重置环境
        self.reset()

    def _get_chinese_font(self):
        """获取支持中文的字体，使用PIL库"""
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
        # 清除所有演员
        for actor in self.actor_list:
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception as e:
                print(f"销毁演员时出错: {e}")

        self.actor_list = []
        self.other_vehicles = []
        self.pedestrians = []
        self.camera_image = None
        self.prev_steering = 0.0
        self.episode_reward = 0
        self.speed_buffer = []
        self.velocity_check_window.clear()
        self.cruise_control_active = False
        self.low_speed_counter = 0
        self.vehicle_spawned = False
        self.current_stabilization_step = 0

        # 清除非本车道车辆及目的地
        self.offlane_vehicle_destinations.clear()
        for vehicle in self.offlane_vehicles:
            if vehicle and vehicle.is_alive:
                vehicle.destroy()
        self.offlane_vehicles = []

        # 尝试在固定位置生成车辆，带重试机制
        self.vehicle = self._spawn_vehicle()
        if self.vehicle is None:
            print("无法生成车辆，尝试重新连接到CARLA服务器...")
            # 尝试重新连接服务器
            self.client = carla.Client('localhost', 2000)
            self.client.set_timeout(20.0)
            self.world = self.client.get_world()
            self.vehicle = self._spawn_vehicle()

        if self.vehicle is None:
            raise RuntimeError("经过多次尝试后仍无法生成车辆，请检查CARLA服务器状态")

        # 生成行驶的非本车道车辆
        self._spawn_traffic_vehicles()

        # 添加前置摄像头
        self._setup_camera()

        # 等待摄像头图像
        camera_wait_counter = 0
        while self.camera_image is None and camera_wait_counter < 50:
            time.sleep(0.1)
            camera_wait_counter += 1

        if self.camera_image is None:
            print("警告: 未能获取摄像头图像，可能影响观测")

        # 初始化状态变量
        self.initial_yaw = self.vehicle.get_transform().rotation.yaw
        self.speed = 0.0
        self.steering = 0.0
        self.consecutive_good_steps = 0

        # 获取车道宽度
        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())
        self.lane_width = waypoint.lane_width

        # 增加回合计数
        self.episode_counter += 1

        return self._get_observation()

    def _spawn_traffic_vehicles(self):
        """生成在各自车道行驶的非本车道车辆"""
        ego_waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())
        ego_lane_id = ego_waypoint.lane_id  # 本车道ID

        # 筛选非本车道的生成点，并按车道分组
        lane_spawns = {}
        for spawn_point in self.all_spawn_points:
            spawn_waypoint = self.world.get_map().get_waypoint(spawn_point.location)
            if spawn_waypoint.lane_id != ego_lane_id:  # 非本车道
                if spawn_waypoint.lane_id not in lane_spawns:
                    lane_spawns[spawn_waypoint.lane_id] = []
                lane_spawns[spawn_waypoint.lane_id].append(spawn_point)

        # 如果没有足够的车道，直接返回
        if len(lane_spawns) == 0:
            print("没有找到合适的非本车道生成点")
            return

        vehicle_bps = self.blueprint_library.filter('vehicle.*')
        spawned_lanes = random.sample(list(lane_spawns.keys()), min(3, len(lane_spawns)))  # 最多从3个不同车道生成

        # 为每个选中的车道生成车辆
        for lane_id in spawned_lanes:
            spawn_points = lane_spawns[lane_id]
            if not spawn_points:
                continue

            # 为该车道生成1-2辆车
            num_vehicles = random.randint(1, 2)
            for _ in range(num_vehicles):
                if len(self.offlane_vehicles) >= self.max_offlane_vehicles:
                    break

                try:
                    # 随机选择该车道的生成点
                    spawn_point = random.choice(spawn_points)
                    vehicle_bp = random.choice(vehicle_bps)

                    # 生成车辆
                    vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
                    self.offlane_vehicles.append(vehicle)
                    self.actor_list.append(vehicle)

                    # 设置交通管理器参数
                    self.tm.auto_lane_change(vehicle, False)  # 禁止自动变道
                    self.tm.ignore_lights_percentage(vehicle, 100)  # 忽略交通灯
                    self.tm.ignore_signs_percentage(vehicle, 100)   # 忽略交通标志

                    # 设置速度（根据车道类型设置不同速度）
                    if lane_id > 0:  # 同向车道
                        speed = random.uniform(30, 50) / 3.6  # 30-50km/h
                    else:  # 对向车道
                        speed = random.uniform(30, 45) / 3.6   # 30-45km/h
                    self.tm.set_speed(vehicle, speed)

                    # 为车辆设置目的地（同车道前方点）
                    self._set_vehicle_destination(vehicle, lane_id)

                except Exception as e:
                    print(f"生成交通车辆失败: {e}")
                    continue

    def _set_vehicle_destination(self, vehicle, lane_id):
        """为车辆设置同车道内的目的地，确保其沿车道行驶"""
        try:
            # 获取车辆当前位置的路点
            current_waypoint = self.world.get_map().get_waypoint(vehicle.get_location())

            # 沿当前车道向前找一个距离适中的点作为目的地
            distance = random.uniform(50, 150)  # 50-150米远
            target_waypoint = current_waypoint
            remaining_distance = distance

            # 沿车道线寻找目标点
            while remaining_distance > 0:
                next_waypoints = target_waypoint.next(10.0)  # 每次向前10米
                if not next_waypoints:
                    break

                # 确保下一个路点还是同一车道
                valid_next = [wp for wp in next_waypoints if wp.lane_id == lane_id]
                if not valid_next:
                    break

                target_waypoint = valid_next[0]
                remaining_distance -= 10.0

            # 设置目的地
            destination = target_waypoint.transform.location
            self.tm.set_desired_speed(vehicle, self.tm.get_speed(vehicle))
            self.offlane_vehicle_destinations[vehicle.id] = destination

            # 让车辆驶向目的地
            self.tm.force_lane_change(vehicle, False)  # 禁止强制变道
            self.tm.set_path(vehicle, [destination])

        except Exception as e:
            print(f"设置车辆目的地失败: {e}")

    def _update_traffic_destinations(self):
        """更新交通车辆的目的地（当到达当前目的地时）"""
        for vehicle in self.offlane_vehicles:
            if not vehicle or not vehicle.is_alive:
                continue

            vehicle_id = vehicle.id
            if vehicle_id not in self.offlane_vehicle_destinations:
                continue

            # 检查是否接近目的地
            current_loc = vehicle.get_location()
            dest_loc = self.offlane_vehicle_destinations[vehicle_id]
            distance = current_loc.distance(dest_loc)

            # 如果接近目的地或车辆停滞，设置新目的地
            if distance < 10.0 or self._is_vehicle_stopped(vehicle):
                current_waypoint = self.world.get_map().get_waypoint(current_loc)
                self._set_vehicle_destination(vehicle, current_waypoint.lane_id)

    def _is_vehicle_stopped(self, vehicle, threshold=0.1, window=5):
        """检查车辆是否停滞"""
        try:
            velocity = vehicle.get_velocity()
            speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
            return speed < threshold
        except:
            return False

    def _spawn_vehicle(self):
        """在固定位置生成车辆，带重试机制"""
        vehicle_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
        vehicle_bp.set_attribute('color', '255,0,0')  # 红色车辆，便于识别

        self.spawn_attempts = 0
        while self.spawn_attempts < self.spawn_max_attempts:
            self.spawn_attempts += 1
            try:
                # 使用固定的生成点
                vehicle = self.world.spawn_actor(vehicle_bp, self.fixed_spawn_point)
                self.actor_list.append(vehicle)

                # 验证车辆是否真正生成
                if self._validate_vehicle_spawn(vehicle):
                    self.vehicle_spawned = True
                    print(f"车辆在固定位置第 {self.spawn_attempts} 次尝试后成功生成")
                    return vehicle
                else:
                    print(f"车辆生成验证失败，尝试销毁并重试...")
                    vehicle.destroy()
                    if vehicle in self.actor_list:
                        self.actor_list.remove(vehicle)
            except Exception as e:
                print(f"固定位置生成车辆失败 (尝试 {self.spawn_attempts}/{self.spawn_max_attempts}): {e}")
                time.sleep(0.5)  # 等待一下再重试

        print(f"超过最大尝试次数 ({self.spawn_max_attempts})，无法在固定位置生成车辆")
        return None

    def _validate_vehicle_spawn(self, vehicle):
        """验证车辆是否真正生成并可正常工作"""
        try:
            # 检查车辆是否存活
            if not vehicle.is_alive:
                return False

            # 检查是否能获取车辆位置
            location = vehicle.get_location()
            if location is None:
                return False

            # 检查是否能获取车辆速度（初始应为0）
            velocity = vehicle.get_velocity()
            if velocity is None:
                return False

            # 短暂等待后再次检查
            time.sleep(0.2)
            return vehicle.is_alive

        except Exception as e:
            print(f"车辆验证失败: {e}")
            return False

    def _setup_camera(self):
        """设置车辆前置摄像头"""
        camera_bp = self.blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '640')
        camera_bp.set_attribute('image_size_y', '360')
        camera_bp.set_attribute('fov', '80')
        camera_bp.set_attribute('sensor_tick', '0.1')

        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation(pitch=-10))
        self.camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
        self.actor_list.append(self.camera)

        self.camera.listen(lambda image: self._process_camera_image(image))

    def _process_camera_image(self, image):
        """处理摄像头图像"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            self.camera_image = np.reshape(array, (image.height, image.width, 4))[:, :, :3]
        except Exception as e:
            print(f"处理摄像头图像时出错: {e}")
            self.camera_image = None

    def _get_closest_vehicle_distance(self):
        """获取最近车辆的距离"""
        if not self.vehicle or not self.offlane_vehicles:
            return 50.0

        ego_location = self.vehicle.get_location()
        min_distance = 50.0  # 初始化为较远的距离

        for vehicle in self.offlane_vehicles:
            if not vehicle or not vehicle.is_alive:
                continue

            try:
                distance = ego_location.distance(vehicle.get_location())
                if distance < min_distance:
                    min_distance = distance
            except:
                continue

        return min_distance

    def _get_observation(self):
        # 车辆未正确生成时返回默认观测
        if not self.vehicle_spawned or self.vehicle is None:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)

        try:
            # 检查车辆是否仍然存活
            if not self.vehicle.is_alive:
                print("车辆已消失，标记为未生成状态")
                self.vehicle_spawned = False
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)

            # 获取车辆状态
            transform = self.vehicle.get_transform()
            location = transform.location
            rotation = transform.rotation

            # 计算当前速度并平滑
            velocity = self.vehicle.get_velocity()
            current_speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2) * 3.6

            # 速度验证：新生成车辆的速度应该逐渐增加，而非突然达到高速
            self.velocity_check_window.append(current_speed)

            # 车辆刚生成的稳定期内，过滤异常速度
            if self.current_stabilization_step < self.spawn_stabilization_steps:
                # 稳定期内速度不应超过一定阈值
                if current_speed > 20:  # 稳定期内速度不应超过10km/h
                    current_speed = min(current_speed, 10)
                    print(f"稳定期内检测到异常速度 {current_speed:.1f} km/h，已限制")
                self.current_stabilization_step += 1

            # 平滑车速计算（使用最近5帧的平均值）
            self.speed_buffer.append(current_speed)
            if len(self.speed_buffer) > 5:
                self.speed_buffer.pop(0)
            self.speed = np.mean(self.speed_buffer)

            # 检测是否达到目标速度，激活巡航控制
            # 只有在稳定期过后才激活巡航控制
            if (not self.cruise_control_active and
                self.current_stabilization_step >= self.spawn_stabilization_steps and
                self.speed >= self.target_speed - self.speed_tolerance):
                self.cruise_control_active = True
                print(f"已达到目标速度 {self.target_speed} km/h，激活巡航控制")

            # 获取当前车道信息
            waypoint = self.world.get_map().get_waypoint(location)

            # 获取前方车道信息
            future_waypoints = []
            try:
                future_waypoints.append(waypoint.next(5)[0])
                future_waypoints.append(waypoint.next(10)[0])
            except:
                future_waypoints = [waypoint, waypoint]

            # 与当前车道中心的距离
            lane_direction = waypoint.transform.get_forward_vector()
            perpendicular = carla.Vector3D(-lane_direction.y, lane_direction.x, 0.0)
            perpendicular = perpendicular.make_unit_vector()
            to_center = waypoint.transform.location - location
            distance_from_center = to_center.dot(perpendicular)

            # 方向差
            direction_diff = rotation.yaw - waypoint.transform.rotation.yaw
            direction_diff = (direction_diff + 180) % 360 - 180
            direction_diff = np.clip(direction_diff, -30, 30)

            # 车辆当前航向角
            vehicle_heading = rotation.yaw

            # 前方车道的偏离预测
            future_dists = []
            for fw in future_waypoints:
                fw_dir = fw.transform.get_forward_vector()
                fw_perp = carla.Vector3D(-fw_dir.y, fw_dir.x, 0.0)
                fw_perp = fw_perp.make_unit_vector()
                fw_to_center = fw.transform.location - location
                future_dists.append(fw_to_center.dot(fw_perp))

            # 获取最近车辆距离
            closest_vehicle_dist = self._get_closest_vehicle_distance()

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
            print(f"获取观测时出错: {e}")
            # 出错时返回安全的默认观测
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)

    def _calculate_reward(self, observation):
        distance_from_center, direction_diff, speed, heading, future_dist1, future_dist2, closest_vehicle_dist = observation

        # 车辆未正确生成时，返回0奖励
        if not self.vehicle_spawned:
            return 0.0

        # 稳定期内降低速度相关奖励，避免异常值影响学习
        if self.current_stabilization_step < self.spawn_stabilization_steps:
            speed_weight = 0.2  # 降低速度权重
        else:
            speed_weight = 0.4  # 正常权重

        # 1. 车道中心保持奖励
        max_dist = self.lane_width / 2
        normalized_dist = abs(distance_from_center) / max_dist
        lane_reward = 1.0 - (normalized_dist ** 2)
        lane_reward = max(0.0, lane_reward) * 0.3

        # 2. 方向保持奖励
        normalized_dir = abs(direction_diff) / 30.0
        direction_reward = 1.0 - normalized_dir
        direction_reward = max(0.0, direction_reward) * 0.2

        # 3. 速度保持奖励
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

        # 4. 前方车道预测奖励
        future_reward = 0.0
        for fdist in [future_dist1, future_dist2]:
            future_norm = abs(fdist) / max_dist
            future_reward += (1.0 - future_norm)

        future_reward = (future_reward / 2.0) * 0.05

        # 5. 转向平滑奖励
        steering_change = abs(self.steering - self.prev_steering)
        smooth_reward = 1.0 - min(steering_change / 0.1, 1.0)
        smooth_reward *= 0.05

        # 6. 加速阶段的额外奖励
        acceleration_reward = 0.0
        if (not self.cruise_control_active and
            len(self.speed_buffer) > 1 and
            self.current_stabilization_step >= self.spawn_stabilization_steps):
            acceleration = self.speed - self.speed_buffer[-2]
            if 0 < acceleration < 3.0:
                acceleration_reward = min(acceleration * 0.15, 0.3)

        # 7. 与其他车辆保持安全距离奖励
        vehicle_safety_reward = 0.0
        if closest_vehicle_dist > 10.0:  # 安全距离
            vehicle_safety_reward = 0.1
        elif closest_vehicle_dist > 5.0:  # 较近距离
            vehicle_safety_reward = 0.05

        # 总奖励
        total_reward = lane_reward + direction_reward + speed_reward + future_reward + smooth_reward + acceleration_reward + vehicle_safety_reward

        # 惩罚机制
        if abs(distance_from_center) > max_dist * 0.7:
            penalty = (abs(distance_from_center) - max_dist * 0.7) * 3.0
            total_reward -= penalty

        if abs(distance_from_center) > max_dist:
            total_reward -= 10.0

        if abs(direction_diff) > 25:
            total_reward -= 1.0

        if steering_change > 0.15:
            total_reward -= 0.5

        # 速度惩罚
        if not self.cruise_control_active:
            expected_speed = min(self.target_speed, (self.total_steps % self.max_steps_per_episode) * 0.3)
            if speed < expected_speed - 8:
                total_reward -= (expected_speed - speed) * 0.02
        else:
            if speed_error > self.speed_tolerance * 2:
                total_reward -= speed_error * 0.1

        # 与其他车辆距离过近惩罚
        if closest_vehicle_dist < 5.0:
            total_reward -= (5.0 - closest_vehicle_dist) * 0.5
        if closest_vehicle_dist < 2.0:  # 极近距离
            total_reward -= 5.0

        # 超速惩罚 - 稳定期内不惩罚，避免异常值影响
        if self.current_stabilization_step >= self.spawn_stabilization_steps and speed > 60:
            total_reward -= 5.0 + (speed - 60) * 1.0

        if self._check_collision():
            total_reward -= 20.0

        return total_reward

    def _check_collision(self):
        """检查与静态物体或其他车辆的碰撞"""
        if not self.vehicle_spawned or self.vehicle is None:
            return False

        try:
            ego_location = self.vehicle.get_location()

            # 检查与静态物体的碰撞
            for actor in self.world.get_actors().filter('*static*'):
                if ego_location.distance(actor.get_location()) < 1.2:
                    return True

            # 检查与其他车辆的碰撞
            for vehicle in self.offlane_vehicles:
                if vehicle and vehicle.is_alive and ego_location.distance(vehicle.get_location()) < 2.0:
                    return True

            return False
        except Exception as e:
            print(f"碰撞检测出错: {e}")
            return False

    def _is_done(self, observation):
        # 车辆未正确生成时不结束回合，而是尝试重新生成
        if not self.vehicle_spawned:
            print("车辆未正确生成，尝试重置环境...")
            return True

        distance_from_center = observation[0]
        speed = observation[2]
        closest_vehicle_dist = observation[6]
        max_dist = self.lane_width / 2

        # 严重偏离车道才结束
        if abs(distance_from_center) > max_dist * 1.5:
            return True

        # 碰撞检测
        if self._check_collision():
            return True

        # 与其他车辆距离过近
        if closest_vehicle_dist < 1.5:
            return True

        # 严重超速判定为结束 - 稳定期内不判定超速结束
        if self.current_stabilization_step >= self.spawn_stabilization_steps and speed > 65:
            return True

        # 低速判断
        current_step = self.total_steps % self.max_steps_per_episode
        if current_step > 200:  # 允许更长的初始加速时间
            if speed < 20:
                self.low_speed_counter += 1
                if self.low_speed_counter >= 50:
                    print(f"因连续50步低速行驶({speed:.1f} km/h)结束回合")
                    return True
            else:
                self.low_speed_counter = 0

        # 达到最大步数
        if current_step >= self.max_steps_per_episode - 1:
            return True

        return False

    def _display_status(self, observation, reward, done):
        distance_from_center, direction_diff, speed, heading, future_dist1, future_dist2, closest_vehicle_dist = observation

        # 创建状态窗口图像
        status_img = np.ones((450, 600, 3), dtype=np.uint8) * 240
        half_width = self.lane_width / 2 if self.lane_width > 0 else 1.0

        # 显示车辆状态信息
        vehicle_status = "已生成" if self.vehicle_spawned else "未生成"
        stabilization_status = f"稳定中 ({self.current_stabilization_step}/{self.spawn_stabilization_steps})" if self.current_stabilization_step < self.spawn_stabilization_steps else "已稳定"
        cruise_status = "已激活" if self.cruise_control_active else "加速中..."
        low_speed_text = f"低速计数: {self.low_speed_counter}/50" if speed < 20 else ""
        traffic_count = sum(1 for v in self.offlane_vehicles if v and v.is_alive)

        status_texts = [
            f"车辆状态: {vehicle_status}",
            f"系统状态: {stabilization_status}",
            f"交通车辆数: {traffic_count}/{self.max_offlane_vehicles}",
            f"最近车辆距离: {closest_vehicle_dist:.1f} m",
            f"与车道中心距离: {distance_from_center:.2f} m (车道半宽: {half_width:.2f}m)",
            f"方向偏差: {direction_diff:.1f} 度",
            f"车辆速度: {speed:.1f} km/h (目标: {self.target_speed} km/h)",
            f"巡航控制: {cruise_status}",
            low_speed_text,
            f"当前转向角: {self.steering:.3f}",
            f"回合数: {self.episode_counter}, 总步数: {self.total_steps}",
            f"当前奖励: {reward:.2f}",
            f"回合总奖励: {self.episode_reward:.2f}",
            f"状态: {'已结束' if done else '正常行驶'}"
        ]

        # 使用PIL添加中文文本
        y_pos = 30
        for text in status_texts:
            if text:  # 只显示非空文本
                status_img = self.cv2_add_chinese_text(
                    status_img,
                    text,
                    (50, y_pos),  # 位置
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
        speed_ratio = min(speed / 60, 1.0)
        speed_bar_length = int(300 * speed_ratio)
        cv2.rectangle(status_img, (150, 320), (150 + speed_bar_length, 340),
                     (0, 255, 0) if abs(speed - self.target_speed) <= self.speed_tolerance else
                     (0, 255, 255) if speed < self.target_speed else (0, 0, 255), -1)
        cv2.rectangle(status_img, (150, 320), (450, 340), (0, 0, 0), 2)

        # 标记目标速度位置
        target_speed_pos = int(150 + (self.target_speed / 60) * 300)
        cv2.line(status_img, (target_speed_pos, 310), (target_speed_pos, 350), (255, 0, 0), 2)

        status_img = self.cv2_add_chinese_text(
            status_img, f"速度控制", (150, 290), self.font
        )

        cv2.imshow('车道保持状态', status_img)
        cv2.waitKey(1)

    def step(self, action):
        # 车辆未正确生成时不执行动作
        if not self.vehicle_spawned or self.vehicle is None:
            observation = self._get_observation()
            return observation, 0.0, True, {}

        try:
            # 更新交通车辆的目的地（确保它们持续行驶）
            self._update_traffic_destinations()

            # 应用动作，添加转向平滑处理
            steer, throttle = action

            # 转向平滑
            max_steer_change = 0.05
            steer = np.clip(steer, self.prev_steering - max_steer_change, self.prev_steering + max_steer_change)
            self.steering = np.clip(steer, -0.2, 0.2)

            control = carla.VehicleControl()
            control.steer = float(self.steering)
            control.brake = 0.0

            # 速度控制逻辑
            if not self.cruise_control_active:
                # 加速阶段：更激进的油门策略
                speed_ratio = self.speed / self.target_speed  # 0到1之间

                if speed_ratio < 0.3:  # 速度低于目标的30%（<15km/h）
                    # 最大油门，快速起步
                    boosted_throttle = min(throttle * self.acceleration_boost, 1.0)
                    control.throttle = min(float(boosted_throttle), 0.9)
                elif speed_ratio < 0.6:  # 速度在目标的30%-60%之间（15-30km/h）
                    # 较大油门，持续加速
                    boosted_throttle = min(throttle * self.acceleration_boost * 0.9, 1.0)
                    control.throttle = min(float(boosted_throttle), 0.7)
                elif speed_ratio < 0.8:  # 速度在目标的60%-80%之间（30-40km/h）
                    # 中等油门
                    boosted_throttle = min(throttle * self.acceleration_boost * 0.7, 1.0)
                    control.throttle = min(float(boosted_throttle), 0.5)
                else:  # 速度接近目标（40-48km/h）
                    # 温和加速，避免超调
                    control.throttle = min(float(throttle), 0.3)
            else:
                # 巡航阶段：维持在目标速度附近
                speed_error = self.speed - self.target_speed

                if speed_error > self.speed_tolerance:
                    # 高于目标速度，减小油门或轻刹车
                    if speed_error > self.speed_tolerance * 2:
                        # 超出较多，轻刹车
                        control.throttle = 0.0
                        control.brake = 0.15
                    else:
                        # 轻微超出，减小油门
                        control.throttle = max(0.0, float(throttle) * 0.2)
                elif speed_error < -self.speed_tolerance:
                    # 低于目标速度，适当增加油门
                    control.throttle = min(0.3, float(throttle) + 0.1)
                else:
                    # 在目标速度范围内，微调油门维持速度
                    control.throttle = min(0.25, float(throttle) + 0.05)

            # 高速时限制转向幅度，增加稳定性
            if self.speed > 40:
                control.steer *= 0.8  # 高速时转向幅度降低20%
            if self.speed > self.target_speed - 5:
                control.steer *= 0.7  # 接近目标速度时转向幅度再降低30%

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

            info = {
                'distance_from_center': observation[0],
                'direction_diff': observation[1],
                'speed': observation[2],
                'closest_vehicle': observation[6],
                'steering': self.steering,
                'cruise_control_active': self.cruise_control_active,
                'low_speed_counter': self.low_speed_counter,
                'vehicle_spawned': self.vehicle_spawned,
                'stabilization_step': self.current_stabilization_step,
                'traffic_count': sum(1 for v in self.offlane_vehicles if v and v.is_alive),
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
            self.vehicle_spawned = False  # 出错时标记车辆为未生成状态
            observation = self._get_observation()
            return observation, -5.0, True, {'error': str(e)}

    def close(self):
        # 销毁所有窗口
        cv2.destroyWindow('驾驶员视角')
        cv2.destroyWindow('车道保持状态')
        cv2.destroyAllWindows()
        # 销毁非本车道车辆
        for vehicle in self.offlane_vehicles:
            if vehicle and vehicle.is_alive:
                vehicle.destroy()
        # 销毁其他演员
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
        self.num_mixtures = num_mixtures  # 混合模型数量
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
        # 确保缩放参数与输入在同一设备（GPU）
        if self.action_scale is None or self.action_scale.device != state.device:
            self.action_scale = self.action_scale_value.to(state.device)
            self.action_bias = self.action_bias_value.to(state.device)

        x = self.shared(state)

        # 混合系数 (使用softmax确保和为1)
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
        x_t = normal_dist.rsample()  # 重参数化采样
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


# 经验回放缓冲区
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


# 混合高斯SAC算法
class MixtureGaussianSAC:
    def __init__(self, state_dim, action_dim, num_mixtures=5, lr=3e-4, gamma=0.99, tau=0.005, alpha=0.1):
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha

        # 检查GPU是否可用
        if not torch.cuda.is_available():
            raise RuntimeError("没有检测到可用的GPU，请确保CUDA已正确安装")

        # 强制使用GPU
        self.device = torch.device("cuda:0")

        # 初始化网络并直接移动到GPU
        self.actor = MixtureGaussianActor(state_dim, action_dim, num_mixtures).to(self.device)
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

    def select_action(self, state, deterministic=False):
        # 将状态转换为GPU张量
        state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic_action(state)
            else:
                action, _ = self.actor.sample(state)
        # 将结果转换回CPU numpy数组供环境使用
        return action.cpu().numpy().flatten()

    def update(self, replay_buffer, batch_size=256):
        # 采样
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)

        # 将所有数据转换为GPU张量
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device).unsqueeze(1)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device).unsqueeze(1)

        # 更新评论家
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_state)
            q1_target, q2_target = self.critic_target(next_state, next_action)
            q_target = torch.min(q1_target, q2_target) - self.alpha * next_log_prob
            target = reward + (1 - done) * self.gamma * q_target

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 更新演员
        self.actor.requires_grad_(True)
        actor_action, log_prob = self.actor.sample(state)
        q1_actor, q2_actor = self.critic(state, actor_action)
        q_min = torch.min(q1_actor, q2_actor)
        actor_loss = (self.alpha * log_prob - q_min).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 软更新目标网络
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)

        return critic_loss.item(), actor_loss.item()

    def save(self, filename):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
        }, filename)

    def load(self, filename):
        checkpoint = torch.load(filename)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])


def plot_training_results(episode_rewards, critic_losses, actor_losses, save_path='training_results.png'):
    """绘制训练结果的折线图"""
    fig, axs = plt.subplots(3, 1, figsize=(12, 18))

    # 绘制回合奖励图
    axs[0].plot(episode_rewards)
    axs[0].set_title('每回合奖励')
    axs[0].set_xlabel('回合数')
    axs[0].set_ylabel('奖励值')
    axs[0].grid(True)

    # 绘制评论家损失图
    axs[1].plot(critic_losses)
    axs[1].set_title('评论家损失')
    axs[1].set_xlabel('更新步数')
    axs[1].set_ylabel('损失值')
    axs[1].grid(True)

    # 绘制演员损失图
    axs[2].plot(actor_losses)
    axs[2].set_title('演员损失')
    axs[2].set_xlabel('更新步数')
    axs[2].set_ylabel('损失值')
    axs[2].grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"完整训练结果图已保存到 {save_path}")
    plt.close()


def main():
    # 检查CUDA是否可用
    if not torch.cuda.is_available():
        print("错误: 未检测到可用的GPU，请检查CUDA安装")
        return

    print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA版本: {torch.version.cuda}")

    # 重新开始训练
    continue_training = False
    start_timestep = 0

    try:
        env = CarlaLaneKeepingEnv()
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        # 初始化混合高斯SAC算法
        agent = MixtureGaussianSAC(
            state_dim=state_dim,
            action_dim=action_dim,
            num_mixtures=5,
            lr=3e-4,
            gamma=0.99,
            tau=0.005,
            alpha=0.1
        )

        # 经验回放缓冲区
        replay_buffer = ReplayBuffer(1000000)

        # 训练参数设置
        total_timesteps = 300000
        batch_size = 256
        learning_starts = 1000  # 从1000步开始学习
        save_interval = 10000
        checkpoint_dir = "./sac_mixture_checkpoints/"

        # 创建检查点目录
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        # 用于记录训练数据
        episode_rewards = []
        critic_losses = []
        actor_losses = []

        # 训练日志路径
        training_log_path = "training_logs.npz"

        state = env.reset()
        episode_reward = 0
        episode_timesteps = 0

        # 开始训练
        print(f"开始全新训练，将训练到{total_timesteps}步")
        for t in range(start_timestep, total_timesteps):
            episode_timesteps += 1

            # 前期随机探索，偏向加速
            if t < learning_starts:
                action = env.action_space.sample()
                action[1] = max(action[1], 0.6)  # 油门不小于0.6
            else:
                action = agent.select_action(state)

            # 执行动作
            next_state, reward, done, info = env.step(action)
            episode_reward += reward

            # 只有车辆正常生成时才存储经验
            if info.get('vehicle_spawned', False):
                replay_buffer.push(state, action, reward, next_state, done)

            state = next_state

            # 学习更新
            if t >= learning_starts:
                if len(replay_buffer) >= batch_size:
                    critic_loss, actor_loss = agent.update(replay_buffer, batch_size)
                    critic_losses.append(critic_loss)
                    actor_losses.append(actor_loss)
                else:
                    if t % 100 == 0:
                        print(f"缓冲区数据不足 ({len(replay_buffer)}/{batch_size})，暂不更新")

            # 每10000步保存一次模型
            if t % save_interval == 0 and t > 0:
                save_path = f"{checkpoint_dir}carla_sac_mixture_{t}.pth"
                agent.save(save_path)
                print(f"模型已保存到: {save_path}")

            if done:
                episode_rewards.append(episode_reward)
                print(f"回合结束 - 总步数: {t+1}, 回合奖励: {episode_reward:.2f}")
                state = env.reset()
                episode_reward = 0
                episode_timesteps = 0

                # 定期保存训练记录
                if len(episode_rewards) % 10 == 0:
                    np.savez(
                        training_log_path,
                        episode_rewards=episode_rewards,
                        critic_losses=critic_losses,
                        actor_losses=actor_losses
                    )

        # 保存最终模型
        final_model_path = "carla_sac_mixture_final.pth"
        agent.save(final_model_path)
        print(f"最终模型已保存到: {final_model_path}")

        # 保存完整训练记录
        np.savez(
            training_log_path,
            episode_rewards=episode_rewards,
            critic_losses=critic_losses,
            actor_losses=actor_losses
        )

        # 训练完全结束后保存整体图表
        plot_training_results(episode_rewards, critic_losses, actor_losses)

        # 测试最终模型
        print("开始测试最终模型...")
        state = env.reset()
        for _ in range(2000):
            action = agent.select_action(state, deterministic=True)
            next_state, _, done, _ = env.step(action)
            state = next_state
            if done:
                state = env.reset()
            time.sleep(0.05)

    except KeyboardInterrupt:
        # 中断时保存当前进度
        if 'agent' in locals():
            save_path = f"{checkpoint_dir}carla_sac_mixture_interrupted_{t}.pth"
            agent.save(save_path)
            print(f"\n已保存中断时的模型: {save_path}")
        if 'episode_rewards' in locals() and len(episode_rewards) > 0:
            np.savez(
                training_log_path,
                episode_rewards=episode_rewards,
                critic_losses=critic_losses,
                actor_losses=actor_losses
            )
            print("已保存当前训练记录")
    finally:
        if 'env' in locals():
            env.close()


if __name__ == "__main__":
    main()
