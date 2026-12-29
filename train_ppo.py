import carla
import numpy as np
import gym
from gym import spaces
import time
import cv2
import random
from stable_baselines3 import PPO

class CarlaLaneKeepingEnv(gym.Env):
    def __init__(self):
        super(CarlaLaneKeepingEnv, self).__init__()

        # 连接到CARLA服务器
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.load_world('Town05')
        self.blueprint_library = self.world.get_blueprint_library()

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

        # 动作空间
        self.action_space = spaces.Box(
            low=np.array([-0.2, 0.3], dtype=np.float32),
            high=np.array([0.2, 0.6], dtype=np.float32),
            dtype=np.float32
        )

        # 观测空间
        self.observation_space = spaces.Box(
            low=np.array([-2.0, -30.0, 0.0, 0.0, -2.0, -2.0, 0.0], dtype=np.float32),
            high=np.array([2.0, 30.0, 50.0, 360.0, 2.0, 2.0, 50.0], dtype=np.float32),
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
        self.max_steps_per_episode = 1000
        self.episode_reward = 0
        self.other_vehicles = []  # 其他车辆列表
        self.pedestrians = []     # 行人列表

        # 只保留状态监控窗口
        cv2.namedWindow('车道保持状态', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('车道保持状态', 600, 450)

        # 重置环境
        self.reset()

    def reset(self):
        # 清除所有演员
        for actor in self.actor_list:
            actor.destroy()
        self.actor_list = []
        self.other_vehicles = []
        self.pedestrians = []
        self.camera_image = None
        self.prev_steering = 0.0
        self.episode_reward = 0

        # 选择车辆
        vehicle_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
        vehicle_bp.set_attribute('color', '255,0,0')

        # 选择直线路段的生成点
        spawn_points = self.world.get_map().get_spawn_points()
        valid_spawn_points = [spawn_points[34], spawn_points[35], spawn_points[36], spawn_points[42], spawn_points[43]]

        self.vehicle = None
        for spawn_point in valid_spawn_points:
            spawn_point.location.z += 0.3
            try:
                self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
                self.actor_list.append(self.vehicle)
                break
            except Exception as e:
                print(f"生成点 {spawn_point} 失败: {e}")
                continue

        # 如果首选点失败，尝试其他点
        if self.vehicle is None:
            for spawn_point in spawn_points:
                spawn_point.location.z += 0.3
                try:
                    self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
                    self.actor_list.append(self.vehicle)
                    break
                except:
                    continue

        # 添加前置摄像头
        self._setup_camera()

        # 生成其他车辆和行人
        self._spawn_other_vehicles()
        self._spawn_pedestrians()

        # 初始化状态变量
        self.initial_yaw = self.vehicle.get_transform().rotation.yaw
        self.speed = 0.0
        self.steering = 0.0
        self.consecutive_good_steps = 0

        # 获取车道宽度
        waypoint = self.world.get_map().get_waypoint(self.vehicle.get_location())
        self.lane_width = waypoint.lane_width

        # 等待摄像头图像
        while self.camera_image is None:
            time.sleep(0.1)

        # 增加回合计数
        self.episode_counter += 1
        print(f"开始第 {self.episode_counter} 回合")

        return self._get_observation()

    def _setup_camera(self):
        """设置车辆前置摄像头"""
        camera_bp = self.blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '1280')
        camera_bp.set_attribute('image_size_y', '720')
        camera_bp.set_attribute('fov', '80')
        camera_bp.set_attribute('sensor_tick', '0.05')

        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation(pitch=-10))
        self.camera = self.world.spawn_actor(camera_bp, camera_transform, attach_to=self.vehicle)
        self.actor_list.append(self.camera)

        self.camera.listen(lambda image: self._process_camera_image(image))

    def _process_camera_image(self, image):
        """处理摄像头图像"""
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        self.camera_image = np.reshape(array, (image.height, image.width, 4))[:, :, :3]

    def _spawn_other_vehicles(self):
        """生成其他车辆"""
        # 随机生成3-5辆其他车辆
        vehicle_count = random.randint(3, 5)
        vehicle_blueprints = self.blueprint_library.filter('vehicle.*')
        vehicle_blueprints = [bp for bp in vehicle_blueprints if bp.id != 'vehicle.tesla.model3']

        spawn_points = self.world.get_map().get_spawn_points()
        # 从主车辆周围选择生成点
        main_location = self.vehicle.get_location()
        nearby_spawns = []

        for spawn in spawn_points:
            if main_location.distance(spawn.location) > 30 and main_location.distance(spawn.location) < 100:
                nearby_spawns.append(spawn)

        if not nearby_spawns:
            nearby_spawns = spawn_points

        # 随机选择生成点
        selected_spawns = random.sample(nearby_spawns, min(vehicle_count, len(nearby_spawns)))

        for spawn in selected_spawns:
            # 随机选择车辆模型
            vehicle_bp = random.choice(vehicle_blueprints)

            try:
                # 稍微调整生成位置，避免碰撞
                spawn.location.z += 0.3
                vehicle = self.world.spawn_actor(vehicle_bp, spawn)
                self.actor_list.append(vehicle)
                self.other_vehicles.append(vehicle)

                # 给车辆设置随机速度
                speed = random.uniform(10, 30)  # km/h
                vehicle.set_target_velocity(carla.Vector3D(
                    speed * 0.2778 * np.cos(np.radians(spawn.rotation.yaw)),
                    speed * 0.2778 * np.sin(np.radians(spawn.rotation.yaw)),
                    0
                ))
            except Exception as e:
                print(f"生成其他车辆失败: {e}")
                continue

    def _spawn_pedestrians(self):
        """生成行人"""
        # 随机生成5-8个行人
        pedestrian_count = random.randint(5, 8)
        pedestrian_blueprints = self.blueprint_library.filter('walker.pedestrian.*')

        # 获取主车辆位置
        main_location = self.vehicle.get_location()

        # 在主车辆周围生成行人
        for _ in range(pedestrian_count):
            # 随机选择位置（主车辆周围30-80米）
            distance = random.uniform(30, 80)
            angle = random.uniform(0, 2 * np.pi)

            location = carla.Location(
                x=main_location.x + distance * np.cos(angle),
                y=main_location.y + distance * np.sin(angle),
                z=main_location.z + 0.1
            )

            # 检查位置是否在人行道附近（兼容不同CARLA版本）
            waypoint = self.world.get_map().get_waypoint(location)

            # 修复：只检查人行道，移除对Crosswalk的依赖
            if waypoint.lane_type != carla.LaneType.Sidewalk:
                continue

            try:
                # 随机选择行人模型
                pedestrian_bp = random.choice(pedestrian_blueprints)
                pedestrian = self.world.spawn_actor(pedestrian_bp, carla.Transform(location))
                self.actor_list.append(pedestrian)
                self.pedestrians.append(pedestrian)

                # 让行人随机移动
                controller_bp = self.blueprint_library.find('controller.ai.walker')
                controller = self.world.spawn_actor(controller_bp, carla.Transform(), attach_to=pedestrian)
                self.actor_list.append(controller)

                # 设置随机行走速度和目标
                controller.start()
                controller.go_to_location(carla.Location(
                    x=location.x + random.uniform(-20, 20),
                    y=location.y + random.uniform(-20, 20),
                    z=location.z
                ))
                controller.set_max_speed(random.uniform(1.0, 2.0))  # 1-2 m/s
            except Exception as e:
                print(f"生成行人失败: {e}")
                continue

    def _get_closest_vehicle_distance(self):
        """获取最近车辆的距离"""
        if not self.other_vehicles:
            return 50.0  # 没有其他车辆时返回一个较大值

        min_distance = 50.0  # 最大检测距离
        main_location = self.vehicle.get_location()

        for vehicle in self.other_vehicles:
            try:
                distance = main_location.distance(vehicle.get_location())
                if distance < min_distance:
                    min_distance = distance
            except:
                continue

        return min_distance

    def _get_observation(self):
        # 获取车辆状态
        transform = self.vehicle.get_transform()
        location = transform.location
        rotation = transform.rotation

        # 计算当前速度
        velocity = self.vehicle.get_velocity()
        self.speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2) * 3.6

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

        # 获取最近车辆的距离
        closest_vehicle_dist = self._get_closest_vehicle_distance()

        return np.array([
            distance_from_center,
            direction_diff,
            self.speed,
            vehicle_heading,
            future_dists[0],
            future_dists[1],
            closest_vehicle_dist  # 新增：最近车辆距离作为观测
        ], dtype=np.float32)

    def _calculate_reward(self, observation):
        distance_from_center, direction_diff, speed, heading, future_dist1, future_dist2, closest_vehicle_dist = observation

        # 1. 车道中心保持奖励
        max_dist = self.lane_width / 2
        normalized_dist = abs(distance_from_center) / max_dist
        lane_reward = 1.0 - (normalized_dist ** 2)
        lane_reward = max(0.0, lane_reward) * 0.45

        # 2. 方向保持奖励
        normalized_dir = abs(direction_diff) / 30.0
        direction_reward = 1.0 - normalized_dir
        direction_reward = max(0.0, direction_reward) * 0.2

        # 3. 速度保持奖励
        target_speed = 25.0
        speed_diff = abs(speed - target_speed) / target_speed
        speed_reward = 1.0 - min(speed_diff, 1.0)
        speed_reward = max(0.0, speed_reward) * 0.1

        # 4. 前方车道预测奖励
        future_reward = 0.0
        for fdist in [future_dist1, future_dist2]:
            future_norm = abs(fdist) / max_dist
            future_reward += (1.0 - future_norm)

        future_reward = (future_reward / 2.0) * 0.1

        # 5. 转向平滑奖励
        steering_change = abs(self.steering - self.prev_steering)
        smooth_reward = 1.0 - min(steering_change / 0.1, 1.0)
        smooth_reward *= 0.05

        # 6. 连续保持奖励
        consecutive_reward = 0.0
        if abs(distance_from_center) < max_dist * 0.3:
            self.consecutive_good_steps += 1
            consecutive_reward = min(self.consecutive_good_steps / 100.0, 0.1)
        else:
            self.consecutive_good_steps = 0

        # 7. 与其他车辆保持距离的奖励
        vehicle_distance_reward = 0.0
        if closest_vehicle_dist > 10.0:
            vehicle_distance_reward = 0.1
        elif closest_vehicle_dist > 5.0:
            vehicle_distance_reward = 0.05

        # 总奖励
        total_reward = lane_reward + direction_reward + speed_reward + future_reward + consecutive_reward + smooth_reward + vehicle_distance_reward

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

        # 与其他车辆距离过近的惩罚
        if closest_vehicle_dist < 5.0:
            total_reward -= (5.0 - closest_vehicle_dist) * 0.5
        if closest_vehicle_dist < 2.0:
            total_reward -= 5.0

        if self._check_collision():
            total_reward -= 20.0

        return total_reward

    def _check_collision(self):
        # 检查与静态物体的碰撞
        for actor in self.world.get_actors().filter('*static*'):
            if self.vehicle.get_location().distance(actor.get_location()) < 1.2:
                return True

        # 检查与其他车辆的碰撞
        for vehicle in self.other_vehicles:
            try:
                if self.vehicle.get_location().distance(vehicle.get_location()) < 2.0:
                    return True
            except:
                continue

        # 检查与行人的碰撞
        for pedestrian in self.pedestrians:
            try:
                if self.vehicle.get_location().distance(pedestrian.get_location()) < 1.5:
                    return True
            except:
                continue

        return False

    def _is_done(self, observation):
        distance_from_center = observation[0]
        closest_vehicle_dist = observation[6]
        max_dist = self.lane_width / 2

        if abs(distance_from_center) > max_dist * 1.5:
            print(f"严重偏离车道 (距离: {distance_from_center:.2f}m)，结束当前回合")
            return True

        if self._check_collision():
            print("发生碰撞，结束当前回合")
            return True

        if closest_vehicle_dist < 1.0:
            print(f"与其他车辆距离过近 ({closest_vehicle_dist:.2f}m)，结束当前回合")
            return True

        if self.total_steps % self.max_steps_per_episode == 0 and self.total_steps > 0:
            print(f"达到最大步数 ({self.max_steps_per_episode})，结束当前回合")
            return True

        return False

    def _display_status(self, observation, reward, done):
        """只显示状态监控窗口"""
        distance_from_center, direction_diff, speed, heading, future_dist1, future_dist2, closest_vehicle_dist = observation

        # 显示车道保持状态窗口
        status_img = np.ones((450, 600, 3), dtype=np.uint8) * 240
        half_width = self.lane_width / 2

        status_texts = [
            f"与车道中心距离: {distance_from_center:.2f} m (车道半宽: {half_width:.2f}m)",
            f"方向偏差: {direction_diff:.1f} 度",
            f"车辆速度: {speed:.1f} km/h",
            f"当前转向角: {self.steering:.3f}",
            f"最近车辆距离: {closest_vehicle_dist:.1f} m",
            f"其他车辆数: {len(self.other_vehicles)}, 行人数: {len(self.pedestrians)}",
            f"回合数: {self.episode_counter}, 总步数: {self.total_steps}",
            f"当前奖励: {reward:.2f}",
            f"回合总奖励: {self.episode_reward:.2f}",
            f"状态: {'已结束' if done else '正常行驶'}"
        ]

        for i, text in enumerate(status_texts):
            cv2.putText(
                status_img, text, (50, 40 + i * 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA
            )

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
        cv2.imshow('车道保持状态', status_img)
        cv2.waitKey(1)

    def step(self, action):
        # 应用动作，添加转向平滑处理
        steer, throttle = action

        # 转向平滑
        max_steer_change = 0.05
        steer = np.clip(steer, self.prev_steering - max_steer_change, self.prev_steering + max_steer_change)
        self.steering = np.clip(steer, -0.2, 0.2)

        # 如果附近有车辆，适当减速
        observation = self._get_observation()
        closest_vehicle_dist = observation[6]
        if closest_vehicle_dist < 10.0:
            # 距离越近，油门越小
            throttle *= max(0.3, closest_vehicle_dist / 10.0)

        control = carla.VehicleControl()
        control.steer = float(self.steering)
        control.throttle = float(throttle)
        control.brake = 0.0
        if self.speed > 30:
            control.steer *= 0.7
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
            'steering': self.steering,
            'closest_vehicle': closest_vehicle_dist,
            'episode': {
                'r': self.episode_reward,
                'l': self.total_steps % self.max_steps_per_episode,
                't': time.time()
            },
            'total_steps': self.total_steps
        }

        return observation, reward, done, info

    def close(self):
        cv2.destroyAllWindows()
        for actor in self.actor_list:
            actor.destroy()
        print("所有演员已销毁")

def main():
    try:
        env = CarlaLaneKeepingEnv()

        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=8e-5,
            n_steps=2048,
            batch_size=64,
            gamma=0.995,
            ent_coef=0.0005,
            clip_range=0.1,
            n_epochs=30,
            policy_kwargs={'net_arch': [256, 256]}
        )

        total_timesteps = 200000
        print(f"开始车道保持训练，总步数: {total_timesteps}")

        model.learn(total_timesteps=total_timesteps)

        model.save("carla_fixed_lanetype_model")
        print("模型已保存")

        print("开始测试模型...")
        obs = env.reset()
        for _ in range(2000):
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, info = env.step(action)
            if dones:
                print("重置环境进行测试")
                obs = env.reset()
            time.sleep(0.05)

    except KeyboardInterrupt:
        print("训练被手动中断")
    finally:
        if 'env' in locals():
            env.close()

if __name__ == "__main__":
    main()
