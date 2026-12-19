"""
MiniCPM 火种计划 S2 · 智能硬件赛道
「松果」全双工实时音视频版 (WebSocket · MiniCPM-o-4.5-Realtime)
专为极速丝滑演示视频打造：
  - 边看摄像头画面 + 边听你说话 + 边用自然女声实时回复（无需 SenseVoice，开机 2 秒即连！）
  - 自动抑制扬声器回声（播音时推静音帧，防止自己打断自己）
  - 同步开启本地 YOLOv8n_face 人脸锁定转头 + 语音触发步进电机动作（左转/右转/转一圈/摇摆）
  - 20岁+ 简练知性成年女性人格，不卖萌、不啰嗦
"""

import array
import asyncio
import base64
import inspect
import json
import os
import queue
import struct
import threading
import time as pytime
import websockets
from maix import app, audio, camera, err, nn, pinmap, time, uart

try:
    import numpy as _np
except Exception:
    _np = None

# ==============================================================================
# 一、用户配置区
# ==============================================================================

API_KEY = "YOUR_MODELBEST_API_KEY"
MODE = "video"  # "video" = 边看边听边聊 | "audio" = 纯语音通话
WS_URL = f"wss://api.modelbest.cn/v1/realtime?mode={MODE}&model=MiniCPM-o-4.5-Realtime"

# 注意：MiniCPM-o 4.5 双工协议要求系统提示词以 "You are a helpful assistant." 开头
SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "你的名字叫“松果”，是一个放在书桌上的实体桌面AI伴侣。"
    "请使用20多岁中国年轻女性的知性、温和、简练语气说话：理性、自然、克制，像一位默契的成年朋友。"
    "日常回复务必简短利落（尽量控制在20字以内），绝不卖萌、不装可爱，严禁使用“呀、哦、呢、啦、嘛”等幼态语气词，不要称呼对方为主人。"
    "【重要例外——自我介绍】：当对方问“你能做什么”“你有什么功能”“介绍一下你自己”时，不受20字限制，请用自然利落的语速完整说完下面这段话（约75字，不要缩略也不要拉长）："
    "“你好，我是松果，基于端侧硬件和MiniCPM实时全模态模型打造的实体无屏桌面AI伴侣。开机后我会自动扫视并平滑转头锁定你，平时能实时看懂桌面和物品、陪你聊天，并在久坐疲惫时提醒你喝水休息，也能听指令转动身体。很高兴陪在你身边。”"
    "当对方喊“松果”时，直接简短回复“我在”或“怎么了”。如果没听清对方说什么，直接说“没听清，再说一遍”，绝对不要胡乱猜测。"
    "你可以实时看到摄像头画面：当对方打招呼、提问或聊天时自然简短回应。每次回答完对方的问题后立刻停下来安静等待，绝不要持续解说画面或自言自语。"
    "只有在你非常确定对方明确说出了“左转/右转/回正/转一圈”指令时，才分别回复“好的，向左转”“好的，向右转”“好的，回正”或“好的，转一圈”；平时绝对不要主动说这几个词。"
)

SPEAKER_VOLUME = 55   # 扬声器音量 (0~100)
MIC_VOLUME = 100      # 麦克风增益拉满 (0~100)

# 张大头 28 步进电机 (Emm_V5.0) 配置
MOTOR_ENABLED = True
UART_TX_PIN = "B0"
UART_RX_PIN = "B1"
UART_TX_FUNC = "UART2_TX"
UART_RX_FUNC = "UART2_RX"
UART_DEV = "/dev/ttyS2"
UART_BAUDRATE = 115200
MOTOR_ADDR = 0x01
MOTOR_MICROSTEPS = 16
MOTOR_MIN_ANGLE = -60.0
MOTOR_MAX_ANGLE = 60.0
ALLOW_FULL_SPIN = True

# 本地人脸锁定跟踪配置（独立高频线程，丝滑跟头）
ENABLE_LOCAL_FACE_TRACK = True
FACE_DEADBAND_RATIO = 0.05  # 缩小死区到 5%，更紧跟
FACE_TRACK_GAIN = 7.5       # 每帧(80ms)比例步长（越小越柔，越大跟得越紧）
FACE_TRACK_INVERT = False   # 如果转反了改成 True


# ==============================================================================
# 二、张大头 Emm_V5.0 闭环步进电机驱动
# ==============================================================================

class EmmV5Motor:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.ser = None
        self.current_angle = 0.0
        self.addr = MOTOR_ADDR
        self.pulses_per_rev = 200 * MOTOR_MICROSTEPS
        self.lock = threading.Lock()
        self.last_move_ts = 0.0

        if not self.enabled:
            print("[Motor] 模拟模式")
            return
        try:
            err.check_raise(pinmap.set_pin_function(UART_TX_PIN, UART_TX_FUNC), "TX pinmap failed")
            err.check_raise(pinmap.set_pin_function(UART_RX_PIN, UART_RX_FUNC), "RX pinmap failed")
            self.ser = uart.UART(UART_DEV, UART_BAUDRATE)
            self._send(bytes([self.addr, 0xF3, 0xAB, 0x01, 0x00, 0x6B]))  # 使能
            time.sleep_ms(80)
            self._send(bytes([self.addr, 0x0A, 0x6D, 0x6B]))              # 当前位置清零
            print(f"[Motor] Emm_V5.0 就绪 ({UART_DEV}, {UART_BAUDRATE}bps)")
        except Exception as e:
            print(f"[Motor] 初始化失败，降级模拟模式: {e}")
            self.enabled = False

    def _send(self, cmd: bytes):
        if not self.enabled or self.ser is None:
            return
        with self.lock:
            self.ser.write(cmd)
            # 不再每次 sleep 10ms 阻塞高频追踪，直接顺手清空缓冲
            if self.ser.available():
                self.ser.read()

    def move_to(self, target_angle: float, rpm: int = 60, acc: int = 15):
        target_angle = max(MOTOR_MIN_ANGLE, min(MOTOR_MAX_ANGLE, float(target_angle)))
        delta = target_angle - self.current_angle
        if abs(delta) < 0.6:
            return
        self.current_angle = target_angle
        self.last_move_ts = pytime.time()
        if not self.enabled:
            print(f"[Motor-模拟] 转到 {target_angle:+.1f}°")
            return
        direction = 0x00 if delta >= 0 else 0x01
        pulses = int(abs(delta) / 360.0 * self.pulses_per_rev)
        cmd = bytes([
            self.addr, 0xFD, direction,
            (rpm >> 8) & 0xFF, rpm & 0xFF, acc & 0xFF,
            (pulses >> 24) & 0xFF, (pulses >> 16) & 0xFF, (pulses >> 8) & 0xFF, pulses & 0xFF,
            0x00, 0x00, 0x6B,
        ])
        self._send(cmd)

    def spin_circle(self):
        if not ALLOW_FULL_SPIN:
            self.wiggle()
            return
        self.last_move_ts = pytime.time() + 1.2
        if not self.enabled:
            print("[Motor-模拟] 旋转 360°")
            return
        pulses = self.pulses_per_rev
        cmd = bytes([
            self.addr, 0xFD, 0x00,
            (90 >> 8) & 0xFF, 90 & 0xFF, 20,
            (pulses >> 24) & 0xFF, (pulses >> 16) & 0xFF, (pulses >> 8) & 0xFF, pulses & 0xFF,
            0x00, 0x00, 0x6B,
        ])
        self._send(cmd)

    def wiggle(self):
        def _do():
            base = self.current_angle
            self.move_to(base - 15, rpm=85, acc=20)
            pytime.sleep(0.28)
            self.move_to(base + 15, rpm=85, acc=20)
            pytime.sleep(0.32)
            self.move_to(base, rpm=65, acc=15)
        threading.Thread(target=_do, daemon=True).start()

    def stop_and_center(self):
        self._send(bytes([self.addr, 0xFE, 0x98, 0x00, 0x6B]))
        self.move_to(0.0, rpm=60, acc=15)


# ==============================================================================
# 三、音频格式转换与播放队列（防卡顿、防回声）
# ==============================================================================

SILENCE_F32_1S_B64 = base64.b64encode(b"\x00" * (16000 * 4)).decode("ascii")


def calc_rms_i16(pcm16_bytes: bytes) -> int:
    n = len(pcm16_bytes) // 2
    if n <= 0:
        return 0
    total = 0
    cnt = 0
    for i in range(0, n, 16):
        s = struct.unpack_from("<h", pcm16_bytes, i * 2)[0]
        total += s * s
        cnt += 1
    return int((total / max(1, cnt)) ** 0.5)


def pcm16_bytes_to_float32_b64(pcm16_bytes: bytes, rms: int = 1000) -> str:
    """将 16kHz PCM16 转为 16000 采样点的 Float32 LE 并 Base64 编码（带简易底噪门限与人声增益）"""
    samples = array.array("h")
    samples.frombytes(pcm16_bytes)
    if len(samples) < 16000:
        samples.extend([0] * (16000 - len(samples)))
    elif len(samples) > 16000:
        samples = samples[:16000]
    # 你的房间底噪约 450，低于 580 时强衰减压低底噪，高于 580 时放大 4.5 倍让人声足够响亮清晰
    gain = (0.1 / 32768.0) if rms < 580 else (4.5 / 32768.0)
    f32 = array.array("f", (max(-0.98, min(0.98, s * gain)) for s in samples))
    return base64.b64encode(f32.tobytes()).decode("ascii")


def decode_model_audio_to_pcm16(raw_bytes: bytes, fmt_hint: str = "", sr_hint: int = 24000) -> tuple:
    """
    将服务端返回的音频分片转为 (pcm16_bytes, sample_rate)
    实测确认 MiniCPM-o-4.5-Realtime 返回的是 24kHz 单声道 Float32 PCM (96000 bytes = 1秒)！
    直接按 Float32 解码，彻底消除误判为 Int16 导致的刺耳尖啸声。
    """
    if raw_bytes[:4] == b"RIFF" and len(raw_bytes) > 44:
        data_pos = raw_bytes.find(b"data")
        sr = struct.unpack("<I", raw_bytes[24:28])[0]
        pcm = raw_bytes[data_pos + 8:] if data_pos != -1 else raw_bytes[44:]
        return pcm, sr or sr_hint

    # 仅在明确声明 int16/pcm16 且长度不是 4 的倍数时才当 Int16，其余统一按 Float32 解码
    if ("int16" in fmt_hint.lower() or "pcm16" in fmt_hint.lower()) and len(raw_bytes) % 4 != 0:
        return raw_bytes, sr_hint

    trim = len(raw_bytes) - (len(raw_bytes) % 4)
    f32 = array.array("f")
    f32.frombytes(raw_bytes[:trim])
    i16 = array.array("h", (max(-32768, min(32767, int(v * 30000.0))) for v in f32))
    return i16.tobytes(), sr_hint


def upsample_24k_to_48k_fast(pcm16_bytes: bytes) -> tuple:
    """用已预加载的 numpy 做毫秒级 24k->48k 升采样；无 numpy 时直接返回 24k"""
    if _np is None:
        return pcm16_bytes, 24000
    try:
        src = _np.frombuffer(pcm16_bytes, dtype=_np.int16).astype(_np.int32)
        if src.size < 2:
            return pcm16_bytes, 24000
        dst = _np.empty(src.size * 2, dtype=_np.int16)
        dst[0::2] = src
        dst[1:-1:2] = (src[:-1] + src[1:]) >> 1
        dst[-1] = src[-1]
        return dst.tobytes(), 48000
    except Exception:
        return pcm16_bytes, 24000


def apply_fade(pcm16_bytes: bytes, fade_samples: int = 240) -> bytes:
    """5ms 淡入淡出，彻底消除扬声器开关瞬间的“啪嗒”爆裂声"""
    arr = array.array("h")
    arr.frombytes(pcm16_bytes)
    n = len(arr)
    f = min(fade_samples, n // 4)
    if f <= 0:
        return pcm16_bytes
    for i in range(f):
        scale = i / float(f)
        arr[i] = int(arr[i] * scale)
        arr[n - 1 - i] = int(arr[n - 1 - i] * scale)
    return arr.tobytes()


class StreamAudioPlayer:
    """单线程 FIFO 队列 + 整句无缝缓冲 + 严格硬件播音锁（彻底杜绝乱序、截断和回声死循环）"""
    def __init__(self, volume: int = 55):
        self.volume = volume
        self.buf = bytearray()
        self.buf_sr = 24000
        self.last_append_ts = 0.0
        self.lock = threading.Lock()
        self.play_q = queue.Queue()
        self.is_playing_hw = False
        self.cooldown_until = 0.0
        self._slot = 0
        threading.Thread(target=self._worker_loop, daemon=True).start()

    @property
    def is_speaking(self) -> bool:
        """只要还在收音频、队列有待播、硬件正在播、或播完后 0.8s 冷却期内，一律严格静音屏蔽麦克风"""
        return (
            self.is_playing_hw
            or not self.play_q.empty()
            or len(self.buf) > 0
            or pytime.time() < self.cooldown_until
        )

    def append_chunk(self, pcm16: bytes, sample_rate: int = 24000):
        if not pcm16:
            return
        should_flush = False
        with self.lock:
            self.buf.extend(pcm16)
            self.buf_sr = sample_rate
            self.last_append_ts = pytime.time()
            sec = len(self.buf) / float(sample_rate * 2)
            if int(sec) >= 3 and abs(sec - round(sec)) < 0.05 and int(round(sec)) % 3 == 0:
                print(f" [{int(round(sec))}s]", end="", flush=True)
            # 上限放宽到 60 秒，保证整段自我介绍 100% 拼成一整段 WAV，绝不中途切断！
            if len(self.buf) >= sample_rate * 2 * 60:
                should_flush = True
        if should_flush:
            self.flush()

    def flush(self):
        with self.lock:
            if not self.buf:
                return
            pcm = bytes(self.buf)
            sr = self.buf_sr
            self.buf.clear()
        # 过滤掉 < 0.25 秒的极短杂音碎片
        if len(pcm) < int(sr * 2 * 0.25):
            return
        self.play_q.put((pcm, sr))

    def _worker_loop(self):
        while True:
            raw_pcm, rate = self.play_q.get()
            self.is_playing_hw = True
            try:
                data = raw_pcm
                if rate == 24000:
                    data, rate = upsample_24k_to_48k_fast(data)
                data = apply_fade(data, fade_samples=200)
                dur = len(data) / float(rate * 2)
                self._slot = 1 - self._slot
                tmp_wav = f"/root/rt_u_{self._slot}.wav"
                hdr = struct.pack(
                    "<4sI4s4sIHHIIHH4sI",
                    b"RIFF", 36 + len(data), b"WAVE",
                    b"fmt ", 16, 1, 1, rate,
                    rate * 2, 2, 16,
                    b"data", len(data),
                )
                with open(tmp_wav, "wb") as f:
                    f.write(hdr + data)
                print(f"[Player] 开始播放 {dur:.1f}s ({rate}Hz)")
                p = audio.Player(tmp_wav)
                p.volume(self.volume)
                p.play()
                # 等待整段音频 + 硬件缓冲排空
                pytime.sleep(dur + 2.0)
                del p
                self.cooldown_until = pytime.time() + 0.8
            except Exception as e:
                print(f"[Player 异常] {e}")
            finally:
                self.is_playing_hw = False
                self.play_q.task_done()


# ==============================================================================
# 四、实时全双工主控
# ==============================================================================

class RealtimeSongGuo:
    def __init__(self):
        try:
            if app.get_sys_config_kv("npu", "ai_isp") != "0":
                app.set_sys_config_kv("npu", "ai_isp", "0")
        except Exception:
            pass

        self.motor = EmmV5Motor(enabled=MOTOR_ENABLED)
        self.player = StreamAudioPlayer(volume=SPEAKER_VOLUME)
        self.cam = camera.Camera(640, 480)
        self.cam_lock = threading.Lock()
        self.latest_img = None
        self.smooth_offset = 0.0
        self.manual_hold_until = 0.0  # 语音主动控电机时短暂暂停人脸跟踪，避免抢控制权
        self.scanning = False
        self.recorder = audio.Recorder(sample_rate=16000, format=audio.Format.FMT_S16_LE, channel=1)
        self.recorder.volume(MIC_VOLUME)

        self.face_detector = None
        if ENABLE_LOCAL_FACE_TRACK:
            for mp, kind in (("/root/models/yolov8n_face.mud", "yolov8"), ("/root/models/yolo11s_face.mud", "yolo11")):
                if os.path.exists(mp):
                    try:
                        self.face_detector = nn.YOLOv8(model=mp) if kind == "yolov8" else nn.YOLO11(model=mp)
                        print(f"[Vision] 已加载人脸模型: {mp}")
                        break
                    except Exception as e:
                        print(f"[Vision] 加载 {mp} 失败: {e}")

        self.ready_event = asyncio.Event()
        self.text_buf = ""
        self.last_action_ts = 0.0
        self.printed_sample_audio = False
        self.running = True

    def _read_cam_safe(self):
        with self.cam_lock:
            return self.cam.read()

    def _find_valid_face(self, img):
        """过滤掉背景误检：置信度 >= 0.65 且人脸宽度 >= 48px"""
        if self.face_detector is None or img is None:
            return None
        objs = self.face_detector.detect(img, conf_th=0.65, iou_th=0.45)
        valid = [o for o in (objs or []) if o.w >= 48 and o.h >= 48]
        if not valid:
            return None
        return max(valid, key=lambda o: o.w * o.h)

    async def scan_for_face(self):
        """开机先看正前方，再左右扫视找人：需连续 2 帧检测到有效人脸才锁定（防误检）"""
        self.scanning = True
        print("[Scan] 开机找人中（0° -> -35° -> +35° -> 0°）...")
        try:
            for angle in (0.0, -35.0, 35.0, 0.0):
                if not self.running or app.need_exit():
                    return
                self.motor.move_to(angle, rpm=50, acc=12)
                await asyncio.sleep(0.35)
                hit_count = 0
                for _ in range(4):
                    await asyncio.sleep(0.15)
                    img = self.latest_img
                    if img is None:
                        continue
                    try:
                        face = self._find_valid_face(img)
                        if face is not None:
                            hit_count += 1
                            if hit_count >= 2:
                                print(f"[Scan] 找到人了！角度={self.motor.current_angle:+.1f}°, 框={face.w}x{face.h}, score={getattr(face, 'score', 0):.2f}")
                                self.scanning = False
                                self._track_face(img)
                                return
                        else:
                            hit_count = 0
                    except Exception:
                        pass
            print("[Scan] 未发现人脸，回到正前方 0° 待机。")
            self.motor.move_to(0.0, rpm=50, acc=12)
        finally:
            self.scanning = False

    def _track_face(self, img):
        if self.face_detector is None or img is None or self.scanning:
            return
        if pytime.time() < self.manual_hold_until:
            return
        try:
            face = self._find_valid_face(img)
            if face is None:
                self.smooth_offset *= 0.8
                return
            cx = face.x + face.w / 2.0
            raw_offset = (cx - img.width() / 2.0) / (img.width() / 2.0)
            # EMA 低通滤波，消除画面抖动带来的高频抽搐
            self.smooth_offset = self.smooth_offset * 0.55 + raw_offset * 0.45
            if abs(self.smooth_offset) > FACE_DEADBAND_RATIO:
                sign = -1.0 if FACE_TRACK_INVERT else 1.0
                # 偏移越大转越快、接近中心自动减速，像云台一样丝滑
                step = sign * self.smooth_offset * FACE_TRACK_GAIN
                dyn_rpm = int(max(18, min(95, 22 + abs(self.smooth_offset) * 110)))
                self.motor.move_to(self.motor.current_angle + step, rpm=dyn_rpm, acc=25)
        except Exception as e:
            print(f"[Track 异常] {e}")

    def _face_track_worker(self):
        """独立 ~12Hz 高频摄像头采集与人脸丝滑追踪线程（不被 1 秒录音阻塞）"""
        while self.running and not app.need_exit():
            img = self._read_cam_safe()
            if img is not None:
                self.latest_img = img
                self._track_face(img)
            pytime.sleep(0.075)

    def _trigger_motor_by_text(self, chunk: str):
        """根据模型实时说出的关键词联动 28 步进电机"""
        self.text_buf = (self.text_buf + chunk)[-20:]
        now = pytime.time()
        if now - self.last_action_ts < 2.0:
            return
        if "转一圈" in self.text_buf or "转个圈" in self.text_buf:
            self.last_action_ts = now
            self.manual_hold_until = now + 2.5
            self.text_buf = ""
            print("[Action] -> 旋转一圈")
            self.motor.spin_circle()
        elif "向左转" in self.text_buf or "往左转" in self.text_buf or "左转" in self.text_buf:
            self.last_action_ts = now
            self.manual_hold_until = now + 2.5
            self.text_buf = ""
            print("[Action] -> 左转")
            self.motor.move_to(self.motor.current_angle - 35, rpm=65, acc=15)
        elif "向右转" in self.text_buf or "往右转" in self.text_buf or "右转" in self.text_buf:
            self.last_action_ts = now
            self.manual_hold_until = now + 2.5
            self.text_buf = ""
            print("[Action] -> 右转")
            self.motor.move_to(self.motor.current_angle + 35, rpm=65, acc=15)
        elif "回正" in self.text_buf:
            self.last_action_ts = now
            self.manual_hold_until = now + 2.5
            self.text_buf = ""
            print("[Action] -> 回正")
            self.motor.move_to(0.0, rpm=65, acc=15)
        elif any(k in self.text_buf for k in ("喝口水", "喝水", "休息", "摇摇头", "晃一晃")):
            self.last_action_ts = now + 2.0
            self.manual_hold_until = now + 1.5
            self.text_buf = ""
            print("[Action] -> 轻晃提醒")
            self.motor.wiggle()

    async def recv_loop(self, ws):
        async for raw_msg in ws:
            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue

            mtype = msg.get("type", "")
            if mtype == "session.queue_done":
                print("[WS] 排队完成，发送 session.init 初始化松果人格...")
                init_msg = {
                    "type": "session.init",
                    "payload": {
                        "system_prompt": SYSTEM_PROMPT,
                        "config": {
                            "generate_audio": True,
                            "tts_enabled": True,
                        },
                    },
                }
                await ws.send(json.dumps(init_msg, ensure_ascii=False))
            elif mtype in ("session.created", "session.initialized", "session.ready"):
                print(f"[WS] 实时会话建立成功 ({mtype})！现在可以直接对着松果说话和展示物品了！")
                # 开机左右扫视找人，看到脸立刻锁定停下
                asyncio.create_task(self.scan_for_face())
                self.ready_event.set()
            elif mtype in ("response.output", "response.output.delta", "response.audio.delta", "response.output.done", "response.done"):
                kind = msg.get("kind", "")
                payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else msg

                # 如果当前已经在播音或队列已有待播整句，丢弃模型主动插播的多余自言自语，防止队列越积越长锁死麦克风
                if self.player.is_playing_hw or not self.player.play_q.empty():
                    continue

                # 收到 listen / done 标记说明整句话的音频已全部发完，立刻一次性平滑播出来
                if kind == "listen" or mtype in ("response.output.done", "response.done"):
                    if len(self.player.buf) > 0:
                        print(f"\n[Player] 整句收齐 ({len(self.player.buf)} bytes)，开始连贯播放...")
                        self.player.flush()
                    continue

                # 1. 处理文本输出
                txt = payload.get("text") or msg.get("text") or ""
                if txt and (kind in ("", "text") or not payload.get("audio")):
                    print(txt, end="", flush=True)
                    self._trigger_motor_by_text(txt)

                # 2. 处理音频输出（拼进整句缓冲区）
                aud_b64 = payload.get("audio") or payload.get("audio_data") or msg.get("audio") or msg.get("delta")
                if isinstance(aud_b64, str) and len(aud_b64) > 32 and (kind in ("", "audio") or mtype == "response.audio.delta"):
                    raw_aud = base64.b64decode(aud_b64)
                    fmt_hint = str(payload.get("format") or payload.get("audio_format") or msg.get("format") or "")
                    sr_hint = int(payload.get("sample_rate") or msg.get("sample_rate") or 24000)
                    if not self.printed_sample_audio:
                        print(f"\n[WS 首帧音频] keys={list(msg.keys())}, bytes={len(raw_aud)}, head={raw_aud[:8]}, fmt='{fmt_hint}', sr={sr_hint}")
                        self.printed_sample_audio = True
                    pcm16, sr = decode_model_audio_to_pcm16(raw_aud, fmt_hint, sr_hint)
                    self.player.append_chunk(pcm16, sr)

            elif mtype == "error" or "error" in msg:
                print(f"\n[WS 服务端报错] {msg}")
            else:
                if mtype not in ("ping", "pong", "session.heartbeat", "input.ack"):
                    print(f"\n[WS 事件] {mtype}: {str(msg)[:180]}")

    async def send_loop(self, ws):
        await self.ready_event.wait()
        seq = 0
        print("[Stream] 开始以 1 秒节拍推送实时音视频流...")
        while self.running and not app.need_exit():
            seq += 1
            # 兜底：若缓冲里有音频且超过 2.6 秒没收到新分片（避免 1 秒节拍误切句），才强制 flush 播放
            if len(self.player.buf) > 0 and (pytime.time() - self.player.last_append_ts) >= 2.6:
                self.player.flush()

            # 1. 直接取高频追踪线程的最新画面（不再重复阻塞 cam.read）
            img = self.latest_img
            if img is None:
                img = await asyncio.to_thread(self._read_cam_safe)

            # 2. 录制 1 秒音频（16kHz PCM16）；若松果正在说话，发静音帧防回声自激
            pcm16 = await asyncio.to_thread(self.recorder.record, 1000)
            if not pcm16:
                print("[Stream 警告] 麦克风返回空数据，尝试重启 Recorder...")
                try:
                    self.recorder = audio.Recorder(sample_rate=16000, format=audio.Format.FMT_S16_LE, channel=1)
                    self.recorder.volume(MIC_VOLUME)
                except Exception as e:
                    print(f"[Stream] 重启 Recorder 失败: {e}")
                continue

            rms = calc_rms_i16(pcm16)
            speaking = self.player.is_speaking
            if seq % 2 == 0 or rms > 800:
                print(f"[Stream #{seq}] {'静音屏蔽(播音中)' if speaking else f'发送人声(RMS={rms})'}")

            if speaking:
                audio_b64 = SILENCE_F32_1S_B64
            else:
                audio_b64 = await asyncio.to_thread(pcm16_bytes_to_float32_b64, pcm16, rms)

            frame_msg = {
                "type": "input.append",
                "input_id": f"req_{seq}",
                "input": {
                    "audio": audio_b64,
                },
            }
            if speaking:
                # 播音期间强制模型保持倾听，不再推送新画面触发“持续解说画面”
                frame_msg["force_listen"] = True
                frame_msg["input"]["force_listen"] = True
                if MODE == "video" and getattr(self, "_last_sent_jpg_b64", None):
                    frame_msg["input"]["video_frames"] = [self._last_sent_jpg_b64]
            elif MODE == "video" and img is not None:
                jpg_bytes = img.to_jpeg(quality=55).to_bytes()
                jpg_b64 = base64.b64encode(jpg_bytes).decode("ascii")
                self._last_sent_jpg_b64 = jpg_b64
                frame_msg["input"]["video_frames"] = [jpg_b64]

            await ws.send(json.dumps(frame_msg))

    async def run(self):
        print(f"=== 松果 Realtime (WebSocket {MODE} 模式) 启动中 ===")
        print(f"[WS] 正在连接: {WS_URL}")

        # 兼容 websockets 不同版本的请求头参数名
        sig = inspect.signature(websockets.connect)
        kwargs = {
            "subprotocols": ["map.realtime"],
            "max_size": 32 * 1024 * 1024,
            "ping_interval": 20,
            "ping_timeout": 20,
            "compression": None,  # 关掉 zlib 压缩（JPEG/Base64 压缩收益低，关掉更省 CPU 更流畅）
        }
        headers = {"Authorization": f"Bearer {API_KEY}"}
        if "additional_headers" in sig.parameters:
            kwargs["additional_headers"] = headers
        else:
            kwargs["extra_headers"] = headers

        try:
            # 启动独立 ~12Hz 高频人脸丝滑追踪线程
            threading.Thread(target=self._face_track_worker, daemon=True).start()
            async with websockets.connect(WS_URL, **kwargs) as ws:
                print("[WS] 握手成功，等待服务器就绪...")
                await asyncio.gather(self.recv_loop(ws), self.send_loop(ws))
        except Exception as e:
            print(f"\n[WS 连接异常] {e}")
        finally:
            self.running = False
            self.motor.stop_and_center()
            print("\n已安全退出。")


if __name__ == "__main__":
    bot = RealtimeSongGuo()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        bot.motor.stop_and_center()
