"""
MiniCPM 火种计划 S2 · 智能硬件赛道
「松果 (SongGuo)」O5 终审旗舰版 (MiniCPM-o-5.5 + VoxCPM2 + 松果CAM + 张大头 Emm_V5.0)

核心架构与创新：
1. 端云异构协同：端侧 AX630C NPU (~12Hz yolov8n_face 锁脸/扫视/久坐统计) + 云端 MiniCPM-o-5.5 实时全模态大脑
2. 久坐主动开口提醒：连续在座超时后，自动触发闭环电机轻晃 + VoxCPM2 合成知性女声主动关怀（复用单驱动安全播音锁）
3. 跨会话持久化长期记忆 (/root/songguo_memory.json)：自动记录称呼、偏好与今日在座时长，开机与 KV 重连自动注入上下文
4. 端侧全双工工程优化：NumPy 向量化编解码、RAM (/tmp/) 双缓冲 WAV 防截尾、回合状态机、IPv4 极速启动与优雅退出
"""

from __future__ import annotations

import array
import asyncio
import base64
import datetime
import inspect
import json
import os
import queue
import re
import socket
import struct
import threading
import time as pytime
import urllib.request
from dataclasses import dataclass

import websockets
from maix import app, audio, camera, err, nn, pinmap, time, uart


# 后台异步加载 NumPy，避免阻塞开机；未就绪前自动走纯 Python 降级路径
_np = None


def _bg_import_numpy() -> None:
    global _np
    try:
        import numpy as np_mod
        _np = np_mod
    except Exception:
        pass


threading.Thread(target=_bg_import_numpy, daemon=True).start()


# ==============================================================================
# 一、集中配置
# ==============================================================================

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "你的名字叫“松果”，是一个放在书桌上的实体桌面AI伴侣。"
    "请使用20多岁中国年轻女性的知性、温和、简练语气说话：理性、自然、克制，像一位默契的成年朋友。"
    "日常回复务必简短利落（尽量控制在20字以内），绝不卖萌、不装可爱，严禁使用“呀、哦、呢、啦、嘛”等幼态语气词，不要称呼对方为主人。"
    "【重要例外——自我介绍】：当对方问“你能做什么”“介绍一下你自己”时，不受20字限制，请用自然利落的语速完整说完下面这段话（不要缩略也不要拉长）："
    "“你好，我是松果，基于松果CAM和MiniCPM-o 5.5实时全模态模型打造的实体桌面AI伴侣。开机后我会自动扫视并平滑转头锁定你，平时能实时看懂桌面和物品、陪你聊天，也能在久坐疲惫时提醒你喝水休息，还能听指令转动身体。很高兴陪在你身边。”"
    "当对方喊“松果”时，直接简短回复“我在”或“怎么了”。如果没听清对方说什么，直接说“没听清，再说一遍”，绝对不要胡乱猜测。"
    "当对方告诉你他的名字或让你记住某件事时，简短确认（例如“好，记住你叫XX”或“好，记住了，你喜欢XX”）。"
    "每次回答完对方的问题后立刻停下来安静等待，绝不要持续解说画面或自言自语。"
    "只有在你非常确定对方明确说出了“左转/右转/回正/转一圈”指令时，才分别回复“好的，向左转”“好的，向右转”“好的，回正”或“好的，转一圈”；平时绝对不要主动说这几个词。"
)


@dataclass
class Config:
    # 模型与网络
    api_key: str = os.environ.get("MODELBEST_API_KEY", "YOUR_MODELBEST_API_KEY")
    model_name: str = "MiniCPM-o-5.5"
    tts_model: str = "VoxCPM2"
    api_base_url: str = "https://api.modelbest.cn/v1"
    mode: str = "video"
    max_kv_tokens: int = 7200
    ws_open_timeout_s: float = 8.0
    reconnect_delay_s: float = 2.0
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # 音频参数
    speaker_volume: int = 60
    mic_volume: int = 100
    mic_noise_gate_rms: int = 500
    mic_speech_gain: float = 4.0
    mic_noise_gain: float = 0.1
    flush_stall_timeout_s: float = 3.5
    tail_silence_s: float = 0.35
    play_drain_pad_s: float = 1.15
    play_cooldown_s: float = 0.55
    proactive_voice_style: str = "(温柔知性的年轻女声，自然克制，语速适中)"

    # 视觉与编码
    cam_width: int = 640
    cam_height: int = 480
    send_img_width: int = 512
    send_img_height: int = 384
    jpeg_quality: int = 55

    # 张大头 Emm_V5.0 步进电机
    motor_enabled: bool = True
    uart_tx_pin: str = "B0"
    uart_rx_pin: str = "B1"
    uart_tx_func: str = "UART2_TX"
    uart_rx_func: str = "UART2_RX"
    uart_dev: str = "/dev/ttyS2"
    uart_baudrate: int = 115200
    motor_addr: int = 0x01
    motor_microsteps: int = 16
    motor_min_angle: float = -60.0
    motor_max_angle: float = 60.0
    allow_full_spin: bool = True

    # 本地人脸跟踪、久坐主动提醒与持久化记忆
    enable_face_track: bool = True
    face_conf_th: float = 0.65
    face_min_px: int = 48
    face_deadband_ratio: float = 0.05
    face_track_gain: float = 7.5
    face_track_invert: bool = False
    sedentary_remind_min: int = 45  # 连续在座超过该分钟数主动开口+轻晃提醒（演示时可改为 1）
    enable_proactive_voice: bool = True
    memory_file: str = "/root/songguo_memory.json"

    @property
    def ws_url(self) -> str:
        return f"wss://api.modelbest.cn/v1/realtime?mode={self.mode}&model={self.model_name}"


# ==============================================================================
# 二、跨会话持久化长期记忆
# ==============================================================================

class MemoryStore:
    """持久化用户称呼、偏好与每日在座统计，开机与 KV 重连时自动注入 O5 上下文"""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._lock = threading.Lock()
        self.data: dict = {"user_name": "", "facts": [], "daily_stats": {}}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data.update(loaded)
            print(
                f"[Memory] 已加载长期记忆：称呼='{self.data.get('user_name')}', "
                f"偏好条数={len(self.data.get('facts', []))}",
                flush=True,
            )
        except Exception as e:
            print(f"[Memory] 读取失败，使用空记忆: {e}", flush=True)

    def _save_locked(self) -> None:
        try:
            parent = os.path.dirname(self.filepath)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Memory] 保存失败: {e}", flush=True)

    def _ensure_today_locked(self) -> dict:
        key = datetime.datetime.now().strftime("%Y-%m-%d")
        stats = self.data.setdefault("daily_stats", {})
        if key not in stats:
            stats[key] = {"sit_minutes": 0, "reminds": 0}
            for old_k in sorted(stats.keys())[:-14]:
                stats.pop(old_k, None)
        return stats[key]

    @property
    def user_name(self) -> str:
        with self._lock:
            return str(self.data.get("user_name") or "").strip()

    def add_sit_minute(self, delta: int = 1) -> None:
        with self._lock:
            st = self._ensure_today_locked()
            st["sit_minutes"] = int(st.get("sit_minutes", 0)) + delta
            self._save_locked()

    def inc_reminds(self) -> None:
        with self._lock:
            st = self._ensure_today_locked()
            st["reminds"] = int(st.get("reminds", 0)) + 1
            self._save_locked()

    def extract_from_reply(self, full_reply: str) -> None:
        """从松果的自然确认回复中零开销抽取称呼与长期记忆"""
        text = (full_reply or "").strip()
        if not text:
            return
        changed = False
        with self._lock:
            m_name = re.search(r"记住(?:你|您)叫([\u4e00-\u9fa5A-Za-z0-9_]{1,12})", text)
            if m_name:
                name = m_name.group(1).strip()
                if name and name != self.data.get("user_name"):
                    self.data["user_name"] = name
                    print(f"\n[Memory] 已记住用户称呼: {name}", flush=True)
                    changed = True

            m_fact = re.search(r"记住了[，,：:\s]*(.{3,28}?)(?:[。！？!?\n]|$)", text)
            if m_fact:
                fact = m_fact.group(1).strip(" ，。！？,.")
                if fact and not fact.startswith("你叫"):
                    facts = self.data.setdefault("facts", [])
                    if fact not in facts:
                        facts.append(fact)
                        if len(facts) > 12:
                            facts.pop(0)
                        print(f"\n[Memory] 新增长期记忆: {fact}", flush=True)
                        changed = True

            if changed:
                self._save_locked()

    def build_system_prompt(self, base_prompt: str) -> str:
        with self._lock:
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            name = str(self.data.get("user_name") or "").strip()
            facts = list(self.data.get("facts", []))[-10:]
            today = self._ensure_today_locked()
            sit_min = int(today.get("sit_minutes", 0))

        lines = [f"【当前记忆与状态】现在时间是 {now_str}。"]
        if name:
            lines.append(f"对方希望你称呼他为“{name}”。")
        if facts:
            lines.append("你记住的关于对方的信息：" + "；".join(facts) + "。")
        if sit_min > 0:
            lines.append(f"今天你已经陪伴对方在书桌前坐了约 {sit_min} 分钟。")
        return base_prompt + "\n" + "".join(lines)


# ==============================================================================
# 三、张大头 Emm_V5.0 闭环步进电机驱动
# ==============================================================================

class EmmV5Motor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = cfg.motor_enabled
        self.ser = None
        self.current_angle = 0.0
        self.pulses_per_rev = 200 * cfg.motor_microsteps
        self._lock = threading.Lock()
        self.last_move_ts = 0.0

        if not self.enabled:
            print("[Motor] 模拟模式", flush=True)
            return

        try:
            err.check_raise(pinmap.set_pin_function(cfg.uart_tx_pin, cfg.uart_tx_func), "TX pinmap failed")
            err.check_raise(pinmap.set_pin_function(cfg.uart_rx_pin, cfg.uart_rx_func), "RX pinmap failed")
            self.ser = uart.UART(cfg.uart_dev, cfg.uart_baudrate)
            # 使能电机 + 当前位置清零
            self._send(bytes([cfg.motor_addr, 0xF3, 0xAB, 0x01, 0x00, 0x6B]))
            time.sleep_ms(60)
            self._send(bytes([cfg.motor_addr, 0x0A, 0x6D, 0x6B]))
            print(f"[Motor] Emm_V5.0 就绪 ({cfg.uart_dev}, {cfg.uart_baudrate}bps)", flush=True)
        except Exception as e:
            print(f"[Motor] 初始化失败，降级模拟模式: {e}", flush=True)
            self.enabled = False

    def _send(self, cmd: bytes) -> None:
        if not self.enabled or self.ser is None:
            return
        with self._lock:
            self.ser.write(cmd)
            if self.ser.available():
                self.ser.read()

    def move_to(self, target_angle: float, rpm: int = 60, acc: int = 15) -> None:
        target = max(self.cfg.motor_min_angle, min(self.cfg.motor_max_angle, float(target_angle)))
        delta = target - self.current_angle
        if abs(delta) < 0.6:
            return
        self.current_angle = target
        self.last_move_ts = pytime.time()
        if not self.enabled:
            return

        direction = 0x00 if delta >= 0 else 0x01
        pulses = int(abs(delta) / 360.0 * self.pulses_per_rev)
        cmd = bytes([
            self.cfg.motor_addr, 0xFD, direction,
            (rpm >> 8) & 0xFF, rpm & 0xFF, acc & 0xFF,
            (pulses >> 24) & 0xFF, (pulses >> 16) & 0xFF, (pulses >> 8) & 0xFF, pulses & 0xFF,
            0x00, 0x00, 0x6B,
        ])
        self._send(cmd)

    def spin_circle(self) -> None:
        if not self.cfg.allow_full_spin:
            self.wiggle()
            return
        self.last_move_ts = pytime.time() + 1.2
        if not self.enabled:
            return
        pulses = self.pulses_per_rev
        cmd = bytes([
            self.cfg.motor_addr, 0xFD, 0x00,
            (90 >> 8) & 0xFF, 90 & 0xFF, 20,
            (pulses >> 24) & 0xFF, (pulses >> 16) & 0xFF, (pulses >> 8) & 0xFF, pulses & 0xFF,
            0x00, 0x00, 0x6B,
        ])
        self._send(cmd)

    def wiggle(self) -> None:
        def _do() -> None:
            base = self.current_angle
            self.move_to(base - 15.0, rpm=85, acc=20)
            pytime.sleep(0.28)
            self.move_to(base + 15.0, rpm=85, acc=20)
            pytime.sleep(0.32)
            self.move_to(base, rpm=65, acc=15)

        threading.Thread(target=_do, daemon=True).start()

    def stop_and_center(self) -> None:
        self._send(bytes([self.cfg.motor_addr, 0xFE, 0x98, 0x00, 0x6B]))
        self.move_to(0.0, rpm=60, acc=15)


# ==============================================================================
# 四、向量化音频编解码 + RAM 双缓冲零卡死播放器 + VoxCPM2 主动播报
# ==============================================================================

SILENCE_F32_1S_B64 = base64.b64encode(b"\x00" * (16000 * 4)).decode("ascii")


class AudioCodec:
    """所有音频转换均优先使用 NumPy 向量化，未加载完成时无缝走纯 Python 回退"""

    @staticmethod
    def calc_rms_i16(pcm16: bytes) -> int:
        if len(pcm16) < 2:
            return 0
        if _np is not None:
            arr = _np.frombuffer(pcm16, dtype="<i2")[::8].astype(_np.float32)
            return int(_np.sqrt(_np.mean(arr * arr))) if arr.size else 0
        n = len(pcm16) // 2
        total, cnt = 0, 0
        for i in range(0, n, 16):
            s = struct.unpack_from("<h", pcm16, i * 2)[0]
            total += s * s
            cnt += 1
        return int((total / max(1, cnt)) ** 0.5)

    @staticmethod
    def pcm16_to_f32_b64(pcm16: bytes, rms: int, cfg: Config) -> str:
        gain = (cfg.mic_noise_gain / 32768.0) if rms < cfg.mic_noise_gate_rms else (cfg.mic_speech_gain / 32768.0)
        if _np is not None:
            src = _np.frombuffer(pcm16, dtype="<i2")
            if src.size < 16000:
                padded = _np.zeros(16000, dtype="<i2")
                padded[:src.size] = src
                src = padded
            elif src.size > 16000:
                src = src[:16000]
            f32 = _np.clip(src.astype(_np.float32) * gain, -0.98, 0.98).astype("<f4")
            return base64.b64encode(f32.tobytes()).decode("ascii")

        samples = array.array("h")
        samples.frombytes(pcm16)
        if len(samples) < 16000:
            samples.extend([0] * (16000 - len(samples)))
        elif len(samples) > 16000:
            samples = samples[:16000]
        f32 = array.array("f", (max(-0.98, min(0.98, s * gain)) for s in samples))
        return base64.b64encode(f32.tobytes()).decode("ascii")

    @staticmethod
    def decode_model_audio_to_pcm16(raw_bytes: bytes, sr_hint: int = 24000) -> tuple[bytes, int]:
        if raw_bytes[:4] == b"RIFF" and len(raw_bytes) > 44:
            data_pos = raw_bytes.find(b"data")
            sr = struct.unpack("<I", raw_bytes[24:28])[0]
            pcm = raw_bytes[data_pos + 8:] if data_pos != -1 else raw_bytes[44:]
            return pcm, sr or sr_hint

        trim = len(raw_bytes) - (len(raw_bytes) % 4)
        if _np is not None:
            f32 = _np.frombuffer(raw_bytes[:trim], dtype="<f4")
            i16 = _np.clip(f32 * 30000.0, -32768, 32767).astype("<i2")
            return i16.tobytes(), sr_hint

        f32 = array.array("f")
        f32.frombytes(raw_bytes[:trim])
        i16 = array.array("h", (max(-32768, min(32767, int(v * 30000.0))) for v in f32))
        return i16.tobytes(), sr_hint

    @staticmethod
    def prepare_playback_pcm(pcm16: bytes, rate: int, tail_silence_s: float) -> tuple[bytes, int]:
        # 24kHz -> 48kHz 线性插值上采样（消除 MaixCAM2 声卡 24kHz 杂音）
        if rate == 24000 and _np is not None:
            src = _np.frombuffer(pcm16, dtype="<i2").astype(_np.int32)
            if src.size >= 2:
                dst = _np.empty(src.size * 2, dtype="<i2")
                dst[0::2] = src
                dst[1:-1:2] = (src[:-1] + src[1:]) >> 1
                dst[-1] = src[-1]
                pcm16 = dst.tobytes()
                rate = 48000

        # 首尾淡入淡出防爆音
        fade_n = 240
        if _np is not None:
            arr = _np.frombuffer(pcm16, dtype="<i2").astype(_np.float32).copy()
            f = min(fade_n, arr.size // 4)
            if f > 0:
                ramp = _np.linspace(0.0, 1.0, f, dtype=_np.float32)
                arr[:f] *= ramp
                arr[-f:] *= ramp[::-1]
            pcm16 = _np.clip(arr, -32768, 32767).astype("<i2").tobytes()
        else:
            arr = array.array("h")
            arr.frombytes(pcm16)
            n = len(arr)
            f = min(fade_n, n // 4)
            for i in range(f):
                scale = i / float(f)
                arr[i] = int(arr[i] * scale)
                arr[n - 1 - i] = int(arr[n - 1 - i] * scale)
            pcm16 = arr.tobytes()

        # 末尾补静音，保证 ALSA 硬件 FIFO 将最后一个字完整推出
        pad_bytes = int(rate * tail_silence_s) * 2
        if pad_bytes > 0:
            pcm16 = pcm16 + (b"\x00" * pad_bytes)
        return pcm16, rate


class WavTurnPlayer:
    """
    基于实测零卡死的整句 WAV 播放器：
    - 使用 /tmp/ 内存盘双缓冲，无 Flash 磨损
    - 严守 AX630C 单音频驱动独占（播放期由 send_loop 暂停 recorder）
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._buf = bytearray()
        self._buf_sr = 24000
        self.last_append_ts = 0.0
        self._lock = threading.Lock()
        self._play_q: queue.Queue[tuple[bytes, int]] = queue.Queue()
        self.is_playing_hw = False
        self.cooldown_until = 0.0
        self._slot = 0
        threading.Thread(target=self._worker_loop, daemon=True).start()

    @property
    def has_buffered(self) -> bool:
        return len(self._buf) > 0

    @property
    def is_speaking(self) -> bool:
        return (
            self.is_playing_hw
            or not self._play_q.empty()
            or len(self._buf) > 0
            or pytime.time() < self.cooldown_until
        )

    def append_chunk(self, pcm16: bytes, sample_rate: int = 24000) -> None:
        if not pcm16:
            return
        with self._lock:
            self._buf.extend(pcm16)
            self._buf_sr = sample_rate
            self.last_append_ts = pytime.time()

    def flush(self) -> None:
        with self._lock:
            if not self._buf:
                return
            pcm = bytes(self._buf)
            sr = self._buf_sr
            self._buf.clear()
        if len(pcm) < int(sr * 2 * 0.20):
            return
        self._play_q.put((pcm, sr))

    def enqueue_pcm(self, pcm16: bytes, sample_rate: int) -> None:
        """供主动关怀播报直接入队，复用同一硬件播音锁"""
        if pcm16 and len(pcm16) >= int(sample_rate * 2 * 0.20):
            self._play_q.put((pcm16, sample_rate))

    def _worker_loop(self) -> None:
        while True:
            raw_pcm, rate = self._play_q.get()
            self.is_playing_hw = True
            try:
                data, out_rate = AudioCodec.prepare_playback_pcm(raw_pcm, rate, self.cfg.tail_silence_s)
                dur = len(data) / float(out_rate * 2)
                self._slot = 1 - self._slot
                tmp_wav = f"/tmp/songguo_play_{self._slot}.wav"

                hdr = struct.pack(
                    "<4sI4s4sIHHIIHH4sI",
                    b"RIFF", 36 + len(data), b"WAVE",
                    b"fmt ", 16, 1, 1, out_rate,
                    out_rate * 2, 2, 16,
                    b"data", len(data),
                )
                with open(tmp_wav, "wb") as f:
                    f.write(hdr + data)

                print(f"\n[Player] 播放 {dur - self.cfg.tail_silence_s:.1f}s ({out_rate}Hz)", flush=True)
                p = audio.Player(tmp_wav)
                p.volume(self.cfg.speaker_volume)
                p.play()
                pytime.sleep(dur + self.cfg.play_drain_pad_s)
                del p
                self.cooldown_until = pytime.time() + self.cfg.play_cooldown_s
            except Exception as e:
                print(f"[Player 异常] {e}", flush=True)
            finally:
                self.is_playing_hw = False
                self._play_q.task_done()


class ProactiveVoiceCare:
    """使用 VoxCPM2 合成主动久坐关怀语音，并经由 WavTurnPlayer 安全播报"""

    def __init__(self, cfg: Config, player: WavTurnPlayer):
        self.cfg = cfg
        self.player = player
        self._busy = False

    def speak_async(self, text: str) -> None:
        if not self.cfg.enable_proactive_voice or self._busy or self.player.is_speaking:
            return
        self._busy = True
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text: str) -> None:
        try:
            payload = json.dumps({
                "model": self.cfg.tts_model,
                "voice": "default",
                "input": f"{self.cfg.proactive_voice_style}{text}",
                "response_format": "wav",
                "stream": False,
            }, ensure_ascii=False).encode("utf-8")

            req = urllib.request.Request(
                f"{self.cfg.api_base_url}/audio/speech",
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.cfg.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
                ct = resp.headers.get("Content-Type", "")

            wav_chunks = bytearray()
            if "text/event-stream" in ct or raw.startswith(b"event:"):
                for line in raw.decode("utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data_str)
                        b64 = obj.get("audio")
                        if isinstance(b64, str) and b64:
                            wav_chunks.extend(base64.b64decode(b64))
                    except Exception:
                        continue
            else:
                wav_chunks.extend(raw)

            if len(wav_chunks) > 44:
                pcm16, sr = AudioCodec.decode_model_audio_to_pcm16(bytes(wav_chunks), sr_hint=24000)
                print(f"\n[Care·主动开口] {text}", flush=True)
                self.player.enqueue_pcm(pcm16, sr)
        except Exception as e:
            print(f"\n[Care·语音降级仅轻晃] {e}", flush=True)
        finally:
            self._busy = False


# ==============================================================================
# 五、本地视觉跟踪 + 开机扫视 + 久坐主动触发
# ==============================================================================

class FaceTracker:
    def __init__(
        self,
        cfg: Config,
        motor: EmmV5Motor,
        memory: MemoryStore,
        care_voice: ProactiveVoiceCare,
    ):
        self.cfg = cfg
        self.motor = motor
        self.memory = memory
        self.care_voice = care_voice
        self.cam = camera.Camera(cfg.cam_width, cfg.cam_height)
        self._cam_lock = threading.Lock()
        self.latest_img = None
        self.detector = None
        self.scanning = False
        self.manual_hold_until = 0.0
        self._smooth_offset = 0.0
        self._running = True

        # 久坐检测状态
        self._present_since: float | None = None
        self._last_seen_ts = 0.0
        self._last_sit_log_ts = 0.0
        self._last_sedentary_alert_ts = 0.0

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        self._running = False

    def hold_manual(self, seconds: float) -> None:
        self.manual_hold_until = max(self.manual_hold_until, pytime.time() + seconds)

    def _load_detector_if_needed(self) -> None:
        if not self.cfg.enable_face_track or self.detector is not None:
            return
        for mp, kind in (("/root/models/yolov8n_face.mud", "yolov8"), ("/root/models/yolo11s_face.mud", "yolo11")):
            if os.path.exists(mp):
                try:
                    self.detector = nn.YOLOv8(model=mp) if kind == "yolov8" else nn.YOLO11(model=mp)
                    print(f"[Vision] 人脸跟踪模型就绪: {mp}", flush=True)
                    return
                except Exception:
                    pass

    def find_valid_face(self, img):
        if self.detector is None or img is None:
            return None
        objs = self.detector.detect(img, conf_th=self.cfg.face_conf_th, iou_th=0.45)
        valid = [o for o in (objs or []) if o.w >= self.cfg.face_min_px and o.h >= self.cfg.face_min_px]
        return max(valid, key=lambda o: o.w * o.h) if valid else None

    def _update_sedentary(self, face_found: bool) -> None:
        now = pytime.time()
        if face_found:
            self._last_seen_ts = now
            if self._present_since is None:
                self._present_since = now
                self._last_sit_log_ts = now

            # 每在座满 1 分钟写入今日累计统计
            if (now - self._last_sit_log_ts) >= 60.0:
                self._last_sit_log_ts = now
                self.memory.add_sit_minute(1)

            sat_s = now - self._present_since
            limit_s = self.cfg.sedentary_remind_min * 60.0
            if limit_s > 0 and sat_s >= limit_s and (now - self._last_sedentary_alert_ts) >= limit_s:
                self._last_sedentary_alert_ts = now
                mins = max(1, int(sat_s // 60))
                print(f"\n[Care] 检测到已连续在座 {mins} 分钟，触发主动关怀提醒", flush=True)
                self.memory.inc_reminds()
                self.hold_manual(2.5)
                self.motor.wiggle()
                name = self.memory.user_name
                prefix = f"{name}，" if name else ""
                self.care_voice.speak_async(f"{prefix}你已经连续坐了{mins}分钟，起身喝口水、活动一下吧。")
        else:
            # 离开超过 2 分钟才重置久坐计时
            if self._present_since is not None and (now - self._last_seen_ts) > 120.0:
                self._present_since = None

    def _loop(self) -> None:
        self._load_detector_if_needed()
        while self._running and not app.need_exit():
            with self._cam_lock:
                img = self.cam.read()
            if img is not None:
                self.latest_img = img
                if not self.scanning and pytime.time() >= self.manual_hold_until:
                    try:
                        face = self.find_valid_face(img)
                        self._update_sedentary(face is not None)
                        if face is None:
                            self._smooth_offset *= 0.8
                        else:
                            cx = face.x + face.w / 2.0
                            raw_off = (cx - img.width() / 2.0) / (img.width() / 2.0)
                            self._smooth_offset = self._smooth_offset * 0.55 + raw_off * 0.45
                            if abs(self._smooth_offset) > self.cfg.face_deadband_ratio:
                                sign = -1.0 if self.cfg.face_track_invert else 1.0
                                step = sign * self._smooth_offset * self.cfg.face_track_gain
                                dyn_rpm = int(max(18, min(95, 22 + abs(self._smooth_offset) * 110)))
                                self.motor.move_to(self.motor.current_angle + step, rpm=dyn_rpm, acc=25)
                    except Exception:
                        pass
            pytime.sleep(0.075)

    async def scan_for_face(self) -> None:
        self.scanning = True
        print("[Scan] 开机找人中（0° -> -35° -> +35° -> 0°）...", flush=True)
        try:
            for angle in (0.0, -35.0, 35.0, 0.0):
                if not self._running or app.need_exit():
                    return
                self.motor.move_to(angle, rpm=50, acc=12)
                await asyncio.sleep(0.32)
                hits = 0
                for _ in range(4):
                    await asyncio.sleep(0.14)
                    face = self.find_valid_face(self.latest_img)
                    if face is not None:
                        hits += 1
                        if hits >= 2:
                            print(f"[Scan] 已锁定人脸！角度={self.motor.current_angle:+.1f}°, 框={face.w}x{face.h}", flush=True)
                            return
                    else:
                        hits = 0
            self.motor.move_to(0.0, rpm=50, acc=12)
        finally:
            self.scanning = False

    def encode_latest_jpeg_b64(self) -> str:
        img = self.latest_img
        if img is None:
            return ""
        try:
            resized = img.resize(self.cfg.send_img_width, self.cfg.send_img_height)
            return base64.b64encode(resized.to_jpeg(quality=self.cfg.jpeg_quality).to_bytes()).decode("ascii")
        except Exception:
            return base64.b64encode(img.to_jpeg(quality=self.cfg.jpeg_quality).to_bytes()).decode("ascii")


# ==============================================================================
# 六、语音文本 -> 实体动作路由器
# ==============================================================================

class ActionRouter:
    def __init__(self, motor: EmmV5Motor, tracker: FaceTracker):
        self.motor = motor
        self.tracker = tracker
        self._buf = ""
        self._last_action_ts = 0.0

    def reset(self) -> None:
        self._buf = ""

    def feed(self, text_chunk: str) -> None:
        self._buf = (self._buf + text_chunk)[-24:]
        now = pytime.time()
        if now - self._last_action_ts < 2.2:
            return

        if "转一圈" in self._buf or "转个圈" in self._buf:
            self._trigger(now, 2.5)
            self.motor.spin_circle()
        elif "向左转" in self._buf or "往左转" in self._buf:
            self._trigger(now, 2.5)
            self.motor.move_to(self.motor.current_angle - 35.0, rpm=65, acc=15)
        elif "向右转" in self._buf or "往右转" in self._buf:
            self._trigger(now, 2.5)
            self.motor.move_to(self.motor.current_angle + 35.0, rpm=65, acc=15)
        elif "回正" in self._buf:
            self._trigger(now, 2.5)
            self.motor.move_to(0.0, rpm=65, acc=15)
        elif any(k in self._buf for k in ("喝口水", "喝水", "休息")):
            self._trigger(now + 1.5, 1.5)
            self.motor.wiggle()

    def _trigger(self, ts: float, hold_s: float) -> None:
        self._last_action_ts = ts
        self.tracker.hold_manual(hold_s)
        self._buf = ""


# ==============================================================================
# 七、松果 O5 主控应用
# ==============================================================================

class SongGuoO5App:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.boot_t0 = pytime.perf_counter()
        self._ensure_ai_isp_off()

        self.memory = MemoryStore(cfg.memory_file)
        self.motor = EmmV5Motor(cfg)
        self.player = WavTurnPlayer(cfg)
        self.care_voice = ProactiveVoiceCare(cfg, self.player)
        self.tracker = FaceTracker(cfg, self.motor, self.memory, self.care_voice)
        self.actions = ActionRouter(self.motor, self.tracker)

        self.recorder = audio.Recorder(sample_rate=16000, format=audio.Format.FMT_S16_LE, channel=1)
        self.recorder.volume(cfg.mic_volume)

        self.running = True
        self.kv_cache_length = 0
        self._last_sent_jpg_b64: str | None = None

    @staticmethod
    def _ensure_ai_isp_off() -> None:
        try:
            if app.get_sys_config_kv("npu", "ai_isp") != "0":
                app.set_sys_config_kv("npu", "ai_isp", "0")
        except Exception:
            pass

    def _build_ws_kwargs(self) -> dict:
        sig = inspect.signature(websockets.connect)
        kwargs = {
            "subprotocols": ["map.realtime"],
            "max_size": 32 * 1024 * 1024,
            "ping_interval": 20,
            "ping_timeout": 20,
            "open_timeout": self.cfg.ws_open_timeout_s,
            "family": socket.AF_INET,  # 强制 IPv4，避免 Wi-Fi IPv6 超时
            "compression": None,
        }
        headers = {"Authorization": f"Bearer {self.cfg.api_key}"}
        if "additional_headers" in sig.parameters:
            kwargs["additional_headers"] = headers
        else:
            kwargs["extra_headers"] = headers
        return kwargs

    async def _run_one_session(self, first_boot: bool) -> None:
        self.kv_cache_length = 0
        ready_event = asyncio.Event()
        stop_sender = asyncio.Event()
        turn_active = False
        turn_text_parts: list[str] = []

        print(f"\n[WS] 连接 {self.cfg.model_name}...", flush=True)
        async with websockets.connect(self.cfg.ws_url, **self._build_ws_kwargs()) as ws:
            print("[WS] 握手成功，等待就绪...", flush=True)

            def _finish_turn() -> None:
                nonlocal turn_active
                turn_active = False
                self.actions.reset()
                if turn_text_parts:
                    self.memory.extract_from_reply("".join(turn_text_parts))
                    turn_text_parts.clear()
                if self.player.has_buffered:
                    self.player.flush()

            async def recv_loop() -> None:
                nonlocal turn_active
                async for raw_msg in ws:
                    try:
                        msg = json.loads(raw_msg)
                    except Exception:
                        continue

                    mtype = msg.get("type", "")
                    met = msg.get("metrics") or {}
                    if isinstance(met, dict) and met.get("kv_cache_length") is not None:
                        self.kv_cache_length = int(met["kv_cache_length"])

                    if mtype in ("session.queued", "session.queue_update"):
                        print(f"[WS 排队中] 位置={msg.get('position')}, 预计={msg.get('estimated_wait_s')}s", flush=True)
                    elif mtype in ("session.queue_done", "queue_done"):
                        prompt_with_mem = self.memory.build_system_prompt(self.cfg.system_prompt)
                        await ws.send(json.dumps({
                            "type": "session.init",
                            "payload": {
                                "system_prompt": prompt_with_mem,
                                "config": {"generate_audio": True, "tts_enabled": True},
                            },
                        }, ensure_ascii=False))
                    elif mtype == "session.created":
                        elapsed = pytime.perf_counter() - self.boot_t0
                        print(f"[WS] {self.cfg.model_name} 就绪！(启动耗时 {elapsed:.1f}s)", flush=True)
                        if first_boot:
                            asyncio.create_task(self.tracker.scan_for_face())
                        ready_event.set()
                    elif mtype in (
                        "response.output.delta", "response.output",
                        "response.output_audio.delta", "response.listen", "response.done",
                    ):
                        kind = msg.get("kind", "")
                        if mtype in ("response.listen", "response.done") or kind == "listen":
                            _finish_turn()
                            if self.kv_cache_length >= self.cfg.max_kv_tokens:
                                print(f"\n[WS] KV={self.kv_cache_length}，回合间隙自动重连刷新...", flush=True)
                                stop_sender.set()
                                await ws.send(json.dumps({"type": "session.close", "reason": "kv_refresh"}))
                                return
                            continue

                        if not turn_active and self.player.is_playing_hw:
                            continue

                        turn_active = True
                        txt = msg.get("text") or ""
                        if txt and (kind in ("", "text") or not msg.get("audio")):
                            print(txt, end="", flush=True)
                            turn_text_parts.append(txt)
                            self.actions.feed(txt)

                        aud_b64 = msg.get("audio")
                        if isinstance(aud_b64, str) and len(aud_b64) > 32 and (
                            kind in ("", "audio") or mtype == "response.output_audio.delta"
                        ):
                            pcm16, sr = AudioCodec.decode_model_audio_to_pcm16(
                                base64.b64decode(aud_b64), int(msg.get("sample_rate") or 24000)
                            )
                            self.player.append_chunk(pcm16, sr)

                        if msg.get("end_of_turn"):
                            _finish_turn()
                    elif mtype == "session.closed":
                        print(f"\n[WS] 会话关闭: {msg.get('reason')}", flush=True)
                        stop_sender.set()
                        return
                    elif mtype == "error" or "error" in msg:
                        print(f"\n[WS 报错] {msg}", flush=True)

            async def send_loop() -> None:
                await ready_event.wait()
                seq = 0
                while self.running and not app.need_exit() and not stop_sender.is_set():
                    seq += 1
                    if self.player.has_buffered and (pytime.time() - self.player.last_append_ts) >= self.cfg.flush_stall_timeout_s:
                        _finish_turn()

                    # 播音或冷却期间绝不调用 recorder.record()，严防 AX630C 驱动死锁与回声
                    if self.player.is_speaking:
                        await asyncio.sleep(1.0)
                        inp = {
                            "audio": SILENCE_F32_1S_B64,
                            "force_listen": False,
                            "max_slice_nums": 1,
                        }
                        if self.cfg.mode == "video" and self._last_sent_jpg_b64:
                            inp["video_frames"] = [self._last_sent_jpg_b64]
                        await ws.send(json.dumps({"type": "input.append", "input": inp}))
                        continue

                    pcm16 = await asyncio.to_thread(self.recorder.record, 1000)
                    if not pcm16:
                        continue

                    rms = AudioCodec.calc_rms_i16(pcm16)
                    if seq % 4 == 0 or rms > 800:
                        print(f"\n[Stream #{seq}] RMS={rms} kv={self.kv_cache_length}", end=" ", flush=True)

                    audio_b64 = await asyncio.to_thread(AudioCodec.pcm16_to_f32_b64, pcm16, rms, self.cfg)
                    jpg_b64 = await asyncio.to_thread(self.tracker.encode_latest_jpeg_b64) if self.cfg.mode == "video" else None
                    if jpg_b64:
                        self._last_sent_jpg_b64 = jpg_b64

                    inp = {"audio": audio_b64, "force_listen": False, "max_slice_nums": 1}
                    if self.cfg.mode == "video" and jpg_b64:
                        inp["video_frames"] = [jpg_b64]
                    await ws.send(json.dumps({"type": "input.append", "input": inp}))

            await asyncio.gather(recv_loop(), send_loop())

    async def run(self) -> None:
        print(f"=== 松果 O5 终审旗舰版 ({self.cfg.model_name}) 启动中 ===", flush=True)
        self.tracker.start()
        first_boot = True
        try:
            while self.running and not app.need_exit():
                try:
                    await self._run_one_session(first_boot=first_boot)
                    first_boot = False
                except (KeyboardInterrupt, SystemExit):
                    break
                except Exception as e:
                    print(f"\n[WS 中断] {e}，{self.cfg.reconnect_delay_s:.0f} 秒后重连...", flush=True)
                if not self.running or app.need_exit():
                    break
                await asyncio.sleep(self.cfg.reconnect_delay_s)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if not self.running:
            return
        self.running = False
        self.tracker.stop()
        self.motor.stop_and_center()
        print("\n[SongGuo] 已安全归零并退出。", flush=True)


if __name__ == "__main__":
    app_instance = SongGuoO5App(Config())
    try:
        asyncio.run(app_instance.run())
    except (KeyboardInterrupt, SystemExit):
        app_instance.shutdown()
