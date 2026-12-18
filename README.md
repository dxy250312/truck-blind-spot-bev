# 卡车盲区视觉识别 · 三路相机鸟瞰拼接

大学生创新创业项目中的单侧 2D 鸟瞰图（BEV）模块。**仅用于学习与实验，不能用于驾驶决策、距离测量或防撞预警。** 三路 135° 摄像头分别覆盖车头、中段与车尾，车头在画面上方。

<img src="docs/demo.png" alt="合成演示，左侧为三路拼接地面，右侧为车身和三个相机位置" width="400">

*合成画面，仅演示拼接方向和三路状态，未做实车标定。*

## 当前实现范围

本模块先完成三路输入到单侧二维鸟瞰图的基础闭环：

```text
前、中、后三路独立采集
  → 有界队列与掉线重连
  → 最近时间戳选帧
  → 每路鱼眼校正与地面映射查找表
  → 重叠区曝光补偿和羽化
  → 统一 2D BEV、风险区与状态显示
```

135°与以后可能更换的 180°镜头共用同一运行逻辑，区别只在每路内参、畸变和外参标定。程序不会每帧运行 SIFT 或重新估计全局单应矩阵。

当前不包含 YOLO 行人检测；本阶段先把三路输入、标定映射、拼接和降级显示跑稳。目标检测以后应优先在三路原图上执行，再把目标脚点投影到 BEV。

## 快速自检

在仓库根目录运行以下命令。建议使用 Python 3.10 或更高版本。普通电脑可在虚拟环境运行 `python3 -m pip install -r requirements.txt`，Jetson 优先使用系统提供的 OpenCV 和 NumPy。

演示和占位配置基于粗对齐配置整理生成。实测安装参数保留在 `config/jetson_three_uvc_135_rough.json`，三份配置均未完成实车几何标定。

```bash
python3 -m unittest discover -s tests -v
python3 three_camera_bev.py \
  --config config/demo_three_135.json \
  --headless \
  --max-frames 120 \
  --snapshot output/demo_last_frame.png
```

演示配置使用三个独立合成视频源，截图会明确显示 `DEMO SOURCE - NOT CALIBRATED`。它只能证明三路采集线程、同步、映射、融合和输出逻辑可运行，不能证明实车标定精度。

## 以视频文件作为输入

复制演示配置，在每路相机中设置 `"source_type": "video_file"` 和 `"source": "../test_videos/front.mp4"`。中段和后段分别换成对应文件名。相对路径从配置文件目录解析。`"loop_file": true` 可开启循环播放。保留未标定状态，需要时用 `--output-video output/run.mp4` 录制合成输出。

## 查看三路实时 2D 俯视拼接

当前实机粗对齐配置记录了车尾 C、中间 B、车头 A 的安装顺序，以及 2.19 m
安装高度、1.095 m 和 0.905 m 的相邻间距。它只用于在地面控制点标定前确认最终版式，
不能用于测距：

```bash
python3 three_camera_bev.py \
  --config config/jetson_three_uvc_135_rough.json \
  --headless \
  --web-host 127.0.0.1 \
  --web-port 8765
```

在运行程序的设备上用浏览器访问 `http://127.0.0.1:8765/`。预览接口没有鉴权，建议只监听本机。输出只包含三路几何拼接、
羽化和车辆矩形，不包含目标检测或风险区。画布方向为车头 A 在上、B 在中、
车尾 C 在下；摄像头安装在车辆矩形左侧，拼接地面也向车辆左侧展开。

`jetson_three_uvc_135_rough.json` 中的单应关系是根据当前安装方向给出的粗略初值。
完成鱼眼内参和地面控制点采集后，应复制为正式配置、替换三路映射参数，并将
`calibration_status` 改为 `verified`。

## 接入三路真实摄像头

1. 同时接入三只摄像头并确认设备：

```bash
v4l2-ctl --list-devices
ls -l /dev/v4l/by-id/
v4l2-ctl -d /dev/video0 --list-formats-ext
lsusb -t
```

2. 复制实机配置，不要直接改示例：

```bash
cp config/jetson_three_uvc_135.example.json config/jetson_three_uvc_135.json
```

3. 把三路 `source` 改为 `/dev/v4l/by-id/` 下稳定设备名。不要长期依赖可能随插拔变化的 `/dev/video0`、`/dev/video1`、`/dev/video2`。

4. 只检查三路采集与掉线重连时，可暂时使用占位映射：

```bash
python3 three_camera_bev.py \
  --config config/jetson_three_uvc_135.json \
  --allow-placeholder
```

占位配置会在画面上显示 `CALIBRATION PLACEHOLDER`，不得作为最终 BEV 或距离测量结果。

5. 完成每路真实标定后，填写 `camera_matrix`、`distortion`、`new_camera_matrix`、地面对应点，并把 `calibration_status` 改为 `verified`：

```bash
python3 three_camera_bev.py --config config/jetson_three_uvc_135.json
```

无显示器部署时增加 `--headless`；需要保存视频时增加 `--output-video output/run.mp4`。

## 标定数据含义

真实 135°镜头建议使用 `fisheye_homography`：

- `camera_matrix`：每只镜头独立标定得到的 $3\times3$ 内参矩阵；
- `distortion`：OpenCV fisheye 模型的 $[k_1,k_2,k_3,k_4]$；
- `new_camera_matrix`：去畸变输出所用的新内参；
- `source_points`：去畸变图上的地面控制点像素；
- `bev_points`：同一批控制点在统一 BEV 画布上的像素坐标；
- `valid_polygon_bev`：该相机在 BEV 中允许贡献画面的范围；
- `feather_radius_px`：重叠边缘的羽化宽度。

若地面控制点多于四组，程序使用 RANSAC 求单应矩阵。实车标定后还应使用未参与求解的独立测量点报告地面位置误差。路面明显起伏时，单平面 BEV 会产生误差。

若后续离线生成了完整 `map_x`、`map_y`，可把 `mapping` 改为 `direct_map` 并指定 `map_file`。运行时仍只执行一次 `cv2.remap`。

## 掉线与同步行为

- 每路都有独立线程和有限队列；慢路不会无限阻塞或积帧。
- 程序以在线队列最新时间的最小值为基准，从每路选择最近帧，并显示最大时间差。
- 单路过期或掉线后，其余两路继续形成降级 BEV，底部状态点会变色。
- 线程会按 `reconnect_seconds` 自动尝试重连。
- USB 摄像头没有共同硬件触发时，软件时间戳只能减少、不能消除曝光时刻差异。

## 当前必须现场补齐的输入

- 三只相机的品牌、型号、USB 序列号、实际格式和帧率；
- 相机在卡车上的高度、俯角、朝向和前中后纵向位置；
- 车辆长度、需要监测的一侧、BEV 米制范围和像素分辨率；
- 三路内参/畸变、统一地面控制点和独立验收点；
- 白天、夜间、逆光及人员跨接缝的同步视频。

在这些数据齐全前，本模块可以验证输入和软件逻辑，但不能宣称已完成可测距的实车 BEV。

## 许可

[MIT](LICENSE)
