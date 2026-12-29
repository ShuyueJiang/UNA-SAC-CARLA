# CARLA 车道保持

在 CARLA 的 Town05 地图中训练车辆保持车道。项目提供两套独立实验，分别使用自定义的混合高斯策略 SAC 和 Stable-Baselines3 的 PPO。

## 相关论文

[**UNA-SAC: An Uncertainty-Aware Nonlinear Arbitration Method for Human–AI Shared Control**](https://doi.org/10.1109/TAI.2026.3652904)<br>
Shuyue Jiang, Yun-Bo Zhao, Yu Kang, Fei Xie, and Yun-Sheng Zhao<br>
*IEEE Transactions on Artificial Intelligence*, 7(7), 3990–4003, 2026

当驾驶员和 AI 给出不同的转向或油门指令时，车辆应该听谁的？论文提出的 UNA-SAC 估计双方动作对应的回报不确定性，再通过非线性仲裁融合控制指令。

![UNA-SAC 框架图，展示 AI 策略、人类策略、回报矩估计与非线性仲裁之间的关系](docs/images/una-sac.png)

*论文图 2 · UNA-SAC 的人机共享控制框架。*

本仓库提供混合高斯 SAC 和 PPO 的车道保持实验。论文中的回报矩网络、人类策略自适应与非线性仲裁模块未包含在当前版本中。

<details>
<summary>查看论文中的直道与弯道驾驶任务</summary>

<img src="docs/images/driving-tasks.png" width="620" alt="直道和弯道的俯视图与驾驶员视角，下方为方向盘、踏板和模拟器屏幕">

*论文图 3 · 上排为直道任务，下排为弯道任务。左侧展示行驶路线，右侧展示驾驶员视角。*

</details>

## 实验入口

| 入口 | 默认实验 | 主要输出 |
| --- | --- | --- |
| `train_sac.py` | 5 个高斯分量，训练 30 万步，每 1 万步保存一次检查点 | `sac_mixture_checkpoints/`、`carla_sac_mixture_final.pth` |
| `evaluate_sac.py` | 使用确定性动作，达到 10 回合或累计 5000 步时结束 | 控制台回合与步数统计 |
| `train_ppo.py` | 训练 20 万步，随后测试 2000 步 | `carla_fixed_lanetype_model.zip` |

## 准备环境

建议从 Python 3.10 的独立环境开始。依赖版本为建议配置，尚未完成仿真联调。

1. 安装 CARLA 和与服务端版本匹配的 Python API，确认当前环境可以执行 `python -c "import carla"`。
2. 运行 SAC 需要支持 CUDA 的 PyTorch。先安装与本机 GPU 环境匹配的版本，再执行以下命令。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

SAC 要求第二条命令输出 `True`。PPO 通过 Shimmy 适配脚本使用的旧版 Gym 接口。

## 运行实验

启动本机 CARLA 服务，确保 `localhost:2000` 可连接，并在有图形界面的桌面中运行。脚本会重新加载 Town05 并清理场景中的车辆，请使用独立仿真实例，每次只运行一个脚本。

在项目根目录训练 SAC，等待生成检查点后即可单独评估。仓库不含预训练权重，请只加载可信来源的模型。

```bash
python train_sac.py
python evaluate_sac.py sac_mixture_checkpoints/carla_sac_mixture_10000.pth
```

完整训练结束后也可以运行 `python evaluate_sac.py carla_sac_mixture_final.pth`。评估脚本输出步数统计，不计算车道保持成功率。

如需运行 PPO 实验，执行以下命令。

```bash
python train_ppo.py
```

训练结果写入当前工作目录。重复训练前请备份需要保留的同名权重和日志。
