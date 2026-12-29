# 松果（SongGuo）—— 桌面 AI 伴侣

![松果封面海报](assets/poster.jpg)

> **OpenBMB · MiniCPM 火种计划 S2 · 智能硬件赛道参赛作品**
>
> 基于 **松果CAM（MaixCAM2 / AX630C）**、**张大头 28 闭环步进电机（Emm_V5.0）** 与 **MiniCPM 系列多模态大模型** 打造的实体桌面 AI 伴侣，主打 **主动提醒、实时视觉交互与自然陪伴**。

---

## 核心特性

- **O5 旗舰全双工音视频交互（`code/songguo_o5.py` · 推荐）**
  - 升级接入 **`MiniCPM-o-5.5`** WebSocket `mode=video` 全双工协议，支持 `max_slice_nums=1` 轻量化 512×384 视觉帧与 16kHz 音频流同步推流。
  - 完整模块化重构（`Config` / `EmmV5Motor` / `AudioCodec` / `WavTurnPlayer` / `FaceTracker` / `ActionRouter` / `SongGuoO5App`），全链路 `numpy` 向量化编解码与 24k→48k 上采样。
  - 针对 AX630C 音频硬件独占优化：RAM (`/tmp/`) 双缓冲 WAV 整句播放 + 0.35s 尾静音防截断 + 播音期静默锁帧，彻底杜绝驱动死锁、回声自激与尾音截断。
  - 极速 IPv4 连接、后台异步加载 NPU 人脸模型与 `numpy`、KV Cache 上限自动优雅重连，以及本地连续在座久坐轻晃提醒。
- **初审版本（`code/desk_pet_realtime.py`）**
  - 基于 `MiniCPM-o-4.5-Realtime` 的初审演示版（实测首帧推理延迟约 138ms）。
- **端侧实时人脸锁定 & 具身动作**
  - 开机自动左右扫视找人（连续 2 帧置信度校验防误检）。
  - 独立 ~12Hz 本地 NPU `yolov8n_face` 人脸追踪线程 + EMA 低通滤波 + 动态变速，驱动张大头 28 闭环步进电机丝滑静音跟头。
  - 支持语音指令控制身体转动（左转、右转、回正、原地旋转 360°、轻晃提醒）。
- **日常长待机模式（`code/desk_pet_v3.py`）**
  - 本地 `SenseVoice` 离线语音识别 + “松果”唤醒词 + 动态自适应底噪降噪。
  - 接入 `MiniCPM-V-4.7` 定时桌面巡检、`MiniCPM5-2B` 对话决策与 `VoxCPM2` 女声合成（支持 SSE 流式 WAV 头修复与 `ref_audio` 音色锁定）。
  - 支持自然语言语音定闹钟与持久化本地长期记忆。

---

## 硬件架构与 3D 打印外壳

![松果内部硬件结构](assets/hardware_internals.jpg)

### 硬件清单
- **主控与音视频**：松果CAM（MaixCAM2 / AX630C，内置摄像头、麦克风、扬声器与 Wi-Fi）
- **执行机构**：张大头 28 闭环步进电机（Emm_V5.0 驱动，UART 115200bps，16 细分）
- **供电**：独立锂电池供电（XT30 接口），无线桌面部署
- **外壳与传动**：SolidWorks 全自主分件建模 + FDM 3D 打印（哑光奶油白绒毛质感外壳 + 深灰旋转底座 + 可拆卸三螺丝弧形背板）

### 串口接线（3.3V TTL 直连）
| 松果CAM (MaixCAM2) | 张大头 Emm_V5.0 | 说明 |
| :--- | :--- | :--- |
| `B0` (`UART2_TX`) | `RX` | 3.3V 串口发送 |
| `B1` (`UART2_RX`) | `TX` | 3.3V 串口接收 |
| `GND` | `GND` | 必须共地 |

---

## 项目目录

```text
SongGuo-DeskPet/
├── assets/
│   ├── poster.jpg              # 16:9 宣传封面海报
│   └── hardware_internals.jpg  # 内部硬件装配实拍图
├── cad/                        # SolidWorks 导出 STEP 3D 打印建模文件
│   ├── 外壳.STEP
│   ├── 底盘.STEP
│   ├── 盖板.STEP
│   ├── 背板.STEP
│   └── 齿轮.STEP
├── code/
│   ├── songguo_o5.py           # 旗舰版：MiniCPM-o-5.5 重构优化版（推荐）
│   ├── desk_pet_realtime.py    # 初审版：MiniCPM-o-4.5-Realtime WebSocket 全双工音视频
│   ├── desk_pet_v3.py          # 长待机版：本地 SenseVoice + MiniCPM-V + MiniCPM5 + VoxCPM2
│   └── test_motor.py           # 张大头 Emm_V5.0 串口通信独立测试脚本
└── README.md
```

---

## 快速开始

1. 在 [ModelBest 端侧开源模型开放平台](https://platform.modelbest.cn) 申请 API Key。
2. 打开 `code/songguo_o5.py`（或 `code/desk_pet_realtime.py` / `code/desk_pet_v3.py`），将配置中的 `YOUR_MODELBEST_API_KEY` 替换为你的真实 API Key（或设置环境变量 `MODELBEST_API_KEY`）。
3. 在 Emm_V5.0 电机背面 OLED 菜单确认：**协议=`Emm_V5`、波特率=`115200`、地址=`1`、校验=`0x6B`、细分=`16`**。
4. 使用 **MaixVision** 连接松果CAM，先运行 `code/test_motor.py` 验证串口通信，再运行 `code/songguo_o5.py` 即可体验！
