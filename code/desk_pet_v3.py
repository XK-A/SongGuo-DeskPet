"""
MiniCPM 火种计划 S2 · 智能硬件赛道
「松果」无屏桌面 AI 伴侣 V3.0 完整主程序（MaixCAM2 + 张大头 28 闭环步进电机 Emm_V5.0）

V3.0 包含全部功能：
  1. 20岁+ 简练知性成年女性人格（不卖萌、禁用幼态语气词，对话≤20字，提醒≤15字）
  2. 声音一致性锁定（VoxCPM2 固定知性女声 + 自动 ref_audio 零样本锁声，带失败自动回退）
  3. 「松果」语音唤醒 + 30秒连续对话窗口（平时说话不误触发，喊“松果”开始聊，30秒内免重复唤醒）
  4. 双向语音对话 + 语音控电机（支持左转/右转/回正/转一圈/摇摆，兼容 SenseVoice 本地离线识别）
  5. 语音定日程 & 精准闹钟（支持倒计时和定点闹钟，断电不丢失）
  6. 本地长期记忆（记住称呼、偏好、今日在座时长、多轮上下文，断电不丢失）
  7. 本地 NPU 人脸实时锁定跟踪（yolov8n_face，带调试日志与一键反转方向开关）
  8. 定时多模态主动提醒（MiniCPM-V-4.7 巡检久坐/疲惫/趴桌/玩手机 + 冷却防唠叨）
"""

import base64
import datetime
import json
import math
import os
import re
import struct
import time as pytime
import requests
from maix import app, audio, camera, err, nn, pinmap, time, uart

# ==============================================================================
# 一、用户配置区（只需要按需改这里）
# ==============================================================================

# 1. ModelBest API 配置
API_KEY = "YOUR_MODELBEST_API_KEY"
BASE_URL = "https://api.modelbest.cn/v1"

VISION_MODEL = "MiniCPM-V-4.7-1B"       # 极速视觉感知（要更细腻可改 "MiniCPM-V-4.7-35B-A3B"）
CHAT_MODEL = "MiniCPM5-2B"              # 极速对话模型（比 15B 思考版快 3~5 倍！）
TTS_MODEL = "VoxCPM2"                   # 语音合成

# 2. 桌宠名字、人格、女声音色与音量配置
PET_NAME = "松果"
PET_PERSONA = (
    f"你是一个放在书桌上的实体桌面AI伴侣，名字叫“{PET_NAME}”。"
    "心智和表达水平相当于20多岁的年轻女性：理性、温和、克制、幽默，像一位默契的成年朋友（不要称呼对方为主人）。"
    "说话务必简练利落，直击重点，绝不啰嗦、不卖萌、不装可爱，严禁使用“呀、哦、呢、啦、嘛、～”等幼态语气词。"
    "你装在步进电机底座上，可以左右转头、摇头、晃动或按要求旋转一圈。"
    f"对方喊“{PET_NAME}”时就是在叫你。"
)
FEMALE_VOICE_STYLE = "(22岁中国年轻女性声音，清晰自然、知性温和，语速适中不拖沓)"
REF_VOICE_WAV = "/root/songguo_voice.wav"  # 放一段 3~8 秒女声 wav 可彻底锁定专属声线
REF_VOICE_TEXT = ""                        # 可选：参考音频对应文字
AUTO_LOCK_FIRST_VOICE = True               # 自动用第一句合格语音锁定声线（想换声音删掉上面文件重启即可）

SPEAKER_VOLUME = 50   # 保留你调好的扬声器音量 (0~100)
MIC_VOLUME = 95       # 麦克风增益拉高 (0~100)，解决“听不见说话”

# 3. 语音唤醒 & 本地 VAD 收音配置
ENABLE_VOICE_CHAT = True
WAKE_WORDS = ("松果", "松国", "松过", "送果", "小松")          # 含常见同音字容错
SLEEP_WORDS = ("退下", "再见", "没事了", "闭嘴", "安静", "先这样")  # 说完提前结束对话窗口
CONVERSATION_ACTIVE_SEC = 30.0  # 唤醒后 30 秒内无需重复喊“松果”，可直接连续对话

VAD_MIN_RMS = 450          # 最低兜底阈值（实际阈值会随房间底噪自动动态抬高，防止一直录音）
VAD_NOISE_MULT = 2.4       # 触发倍数：人声需达到当前环境底噪的 2.4 倍才录音（还误触发就改 3.0）
VAD_SILENCE_SEC = 0.75     # 说完停顿 0.75 秒立刻结束录音（更快响应）
VAD_MAX_RECORD_SEC = 6.0   # 单次最长录音秒数
VAD_MIN_RECORD_SEC = 0.45  # 短于该时长视为杂音

# 4. 张大头 28 步进电机 (Emm_V5.0) 串口配置
MOTOR_ENABLED = True
UART_TX_PIN = "B0"
UART_RX_PIN = "B1"
UART_TX_FUNC = "UART2_TX"
UART_RX_FUNC = "UART2_RX"
UART_DEV = "/dev/ttyS2"
UART_BAUDRATE = 115200
MOTOR_ADDR = 0x01
MOTOR_MICROSTEPS = 16       # 16 细分 => 3200 脉冲/圈
MOTOR_MIN_ANGLE = -60.0     # 左转软件限位（度）
MOTOR_MAX_ANGLE = 60.0      # 右转软件限位（度）
MOTOR_DEFAULT_RPM = 60
MOTOR_DEFAULT_ACC = 15
ALLOW_FULL_SPIN = True      # 装壳后如果内部走线会缠绕，请改成 False

# 5. 人脸锁定跟踪配置
ENABLE_LOCAL_FACE_TRACK = True
FACE_DEADBAND_RATIO = 0.08  # 人脸偏离画面中心超过 8% 就跟着转
FACE_TRACK_GAIN = 16.0      # 跟踪灵敏度（越大转得越快，抖动就调小到 10）
FACE_TRACK_INVERT = False   # 如果发现你往左走它往右转（转反了），改成 True 即可！

# 6. 主动提醒与持久化路径
VISION_CHECK_INTERVAL_SEC = 75
SIT_REMIND_MINUTES = 45
REMIND_COOLDOWN_SEC = 900

MEMORY_FILE = "/root/desk_pet_memory.json"
REMINDERS_FILE = "/root/desk_pet_reminders.json"


# ==============================================================================
# 二、工具函数
# ==============================================================================

def extract_json(text: str) -> dict:
    if not text:
        return {}
    start, end = text.find("{"), text.rfind("}") + 1
    if start == -1 or end <= start:
        return {}
    try:
        return json.loads(text[start:end])
    except Exception:
        return {}


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    data_size = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate,
        sample_rate * channels * 2, channels * 2, 16,
        b"data", data_size,
    )
    return header + pcm_bytes


def calc_pcm16_rms(pcm_bytes: bytes) -> float:
    n = len(pcm_bytes) // 2
    if n <= 0:
        return 0.0
    step = 4
    total = 0.0
    count = 0
    for i in range(0, n, step):
        sample = struct.unpack_from("<h", pcm_bytes, i * 2)[0]
        total += sample * sample
        count += 1
    return math.sqrt(total / max(1, count))


def check_wake_word(text: str):
    """检查是否包含唤醒词，返回 (is_woken, 去掉唤醒词后的剩余文本)"""
    for w in WAKE_WORDS:
        if w in text:
            rest = text.replace(w, "").strip(" ，。！？、,.!?:：")
            return True, rest
    return False, text


# ==============================================================================
# 三、本地长期记忆系统（持久化 JSON）
# ==============================================================================

class MemoryStore:
    def __init__(self, filepath: str = MEMORY_FILE):
        self.filepath = filepath
        self.data = {"user_name": "", "facts": [], "daily_stats": {}, "recent_dialogue": []}
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.data.update(json.load(f))
                print(f"[Memory] 已加载长期记忆：称呼='{self.data.get('user_name')}', 记忆条数={len(self.data.get('facts', []))}")
            except Exception as e:
                print(f"[Memory] 读取失败，使用空记忆: {e}")

    def save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Memory] 保存失败: {e}")

    def _ensure_today(self) -> dict:
        key = datetime.datetime.now().strftime("%Y-%m-%d")
        if key not in self.data["daily_stats"]:
            self.data["daily_stats"][key] = {"sit_minutes": 0.0, "reminds": 0, "chats": 0}
            for old_k in sorted(self.data["daily_stats"].keys())[:-14]:
                self.data["daily_stats"].pop(old_k, None)
        return self.data["daily_stats"][key]

    def add_sit_minutes(self, delta_min: float):
        st = self._ensure_today()
        st["sit_minutes"] = round(st["sit_minutes"] + delta_min, 1)
        self.save()

    def inc_reminds(self):
        self._ensure_today()["reminds"] += 1
        self.save()

    def set_user_name(self, name: str):
        name = (name or "").strip()
        if name and name != self.data.get("user_name"):
            self.data["user_name"] = name
            print(f"[Memory] 记住称呼: {name}")
            self.save()

    def add_fact(self, fact: str):
        fact = (fact or "").strip()
        if not fact:
            return
        facts = self.data.setdefault("facts", [])
        if fact not in facts:
            facts.append(fact)
            if len(facts) > 30:
                facts.pop(0)
            print(f"[Memory] 新增长期记忆: {fact}")
            self.save()

    def add_dialogue(self, user_text: str, pet_text: str):
        self._ensure_today()["chats"] += 1
        hist = self.data.setdefault("recent_dialogue", [])
        hist.append({"time": datetime.datetime.now().strftime("%H:%M"), "user": user_text, "pet": pet_text})
        if len(hist) > 6:
            hist.pop(0)
        self.save()

    def summary_for_prompt(self) -> dict:
        return {
            "current_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_name": self.data.get("user_name") or "未设置",
            "long_term_facts": self.data.get("facts", [])[-15:],
            "today_stats": self._ensure_today(),
            "recent_dialogue": self.data.get("recent_dialogue", [])[-4:],
        }


# ==============================================================================
# 四、日程与精准闹钟管理器（持久化 JSON）
# ==============================================================================

class ReminderManager:
    def __init__(self, filepath: str = REMINDERS_FILE):
        self.filepath = filepath
        self.items = []
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.items = json.load(f)
                now = pytime.time()
                self.items = [x for x in self.items if x.get("trigger_ts", 0) > now - 30]
                print(f"[Reminder] 已加载 {len(self.items)} 条待触发提醒")
            except Exception:
                self.items = []

    def save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.items, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Reminder] 保存失败: {e}")

    def add_by_delay(self, delay_minutes: float, content: str):
        trigger_ts = pytime.time() + max(0.2, float(delay_minutes)) * 60.0
        time_str = datetime.datetime.fromtimestamp(trigger_ts).strftime("%H:%M")
        self.items.append({"id": int(pytime.time() * 1000), "trigger_ts": trigger_ts, "time_str": time_str, "content": content.strip()})
        self.save()
        print(f"[Reminder] 已添加倒计时提醒：{time_str} -> {content}")

    def add_by_clock(self, hhmm: str, content: str):
        parts = hhmm.strip().replace("：", ":").split(":")
        hour, minute = int(parts[0]), int(parts[1])
        now_dt = datetime.datetime.now()
        target = now_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now_dt:
            target += datetime.timedelta(days=1)
        self.items.append({"id": int(pytime.time() * 1000), "trigger_ts": target.timestamp(), "time_str": target.strftime("%m-%d %H:%M"), "content": content.strip()})
        self.save()
        print(f"[Reminder] 已添加定点提醒：{target.strftime('%m-%d %H:%M')} -> {content}")

    def clear_all(self):
        self.items = []
        self.save()
        print("[Reminder] 已清空全部提醒")

    def pop_due_reminders(self) -> list:
        now = pytime.time()
        due = [x for x in self.items if x.get("trigger_ts", 0) <= now]
        if due:
            self.items = [x for x in self.items if x.get("trigger_ts", 0) > now]
            self.save()
        return due

    def list_brief(self) -> list:
        return [{"time": x["time_str"], "content": x["content"]} for x in self.items]


# ==============================================================================
# 五、张大头 Emm_V5.0 闭环步进电机驱动
# ==============================================================================

class EmmV5Motor:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.ser = None
        self.current_angle = 0.0
        self.addr = MOTOR_ADDR
        self.pulses_per_rev = 200 * MOTOR_MICROSTEPS
        self.last_move_ts = 0.0

        if not self.enabled:
            print("[Motor] 电机未启用（模拟模式）")
            return

        try:
            err.check_raise(pinmap.set_pin_function(UART_TX_PIN, UART_TX_FUNC), "TX pinmap failed")
            err.check_raise(pinmap.set_pin_function(UART_RX_PIN, UART_RX_FUNC), "RX pinmap failed")
            self.ser = uart.UART(UART_DEV, UART_BAUDRATE)
            self.set_enable(True)
            time.sleep_ms(100)
            self.zero_current_pos()
            print(f"[Motor] Emm_V5.0 初始化成功 ({UART_DEV}, {UART_BAUDRATE}bps)")
        except Exception as e:
            print(f"[Motor] 初始化失败，降级为无电机模拟模式: {e}")
            self.enabled = False

    def _send(self, cmd: bytes):
        if not self.enabled or self.ser is None:
            return
        self.ser.write(cmd)
        time.sleep_ms(12)
        self.ser.read()

    def set_enable(self, state: bool):
        self._send(bytes([self.addr, 0xF3, 0xAB, 0x01 if state else 0x00, 0x00, 0x6B]))

    def zero_current_pos(self):
        self._send(bytes([self.addr, 0x0A, 0x6D, 0x6B]))
        self.current_angle = 0.0

    def stop_now(self):
        self._send(bytes([self.addr, 0xFE, 0x98, 0x00, 0x6B]))

    def move_to(self, target_angle: float, rpm: int = MOTOR_DEFAULT_RPM, acc: int = MOTOR_DEFAULT_ACC, wait: bool = False):
        target_angle = max(MOTOR_MIN_ANGLE, min(MOTOR_MAX_ANGLE, float(target_angle)))
        delta = target_angle - self.current_angle
        if abs(delta) < 1.2:
            return

        if not self.enabled:
            print(f"[Motor-模拟] 转到 {target_angle:.1f}° (相对 {delta:+.1f}°)")
            self.current_angle = target_angle
            return

        direction = 0x00 if delta >= 0 else 0x01
        pulses = int(abs(delta) / 360.0 * self.pulses_per_rev)
        cmd = bytes([
            self.addr, 0xFD, direction,
            (rpm >> 8) & 0xFF, rpm & 0xFF,
            acc & 0xFF,
            (pulses >> 24) & 0xFF, (pulses >> 16) & 0xFF, (pulses >> 8) & 0xFF, pulses & 0xFF,
            0x00, 0x00, 0x6B,
        ])
        self._send(cmd)
        self.current_angle = target_angle
        self.last_move_ts = pytime.time()

        if wait:
            est_ms = int((abs(delta) / max(1, rpm * 6.0)) * 1000) + 280
            time.sleep_ms(min(2000, max(250, est_ms)))

    def look_center(self):
        self.move_to(0.0, rpm=60, acc=15, wait=True)

    def wiggle_remind(self):
        base = self.current_angle
        self.move_to(base - 15, rpm=85, acc=20, wait=True)
        self.move_to(base + 15, rpm=85, acc=20, wait=True)
        self.move_to(base, rpm=60, acc=15, wait=True)

    def happy_wiggle(self):
        base = self.current_angle
        for offset in (-18, 18, -10, 10, 0):
            self.move_to(base + offset, rpm=100, acc=25, wait=True)

    def gentle_tilt(self):
        base = self.current_angle
        self.move_to(base + 15, rpm=55, acc=12, wait=True)
        time.sleep_ms(220)
        self.move_to(base, rpm=55, acc=12, wait=True)

    def sleep_pose(self):
        self.move_to(-45.0, rpm=35, acc=10, wait=True)

    def turn_left(self):
        self.move_to(self.current_angle - 35.0, rpm=70, acc=18, wait=True)

    def turn_right(self):
        self.move_to(self.current_angle + 35.0, rpm=70, acc=18, wait=True)

    def spin_circle(self):
        if not ALLOW_FULL_SPIN:
            self.happy_wiggle()
            return
        if not self.enabled:
            print("[Motor-模拟] 原地旋转 360°")
            return
        pulses = self.pulses_per_rev
        rpm, acc = 90, 20
        cmd = bytes([
            self.addr, 0xFD, 0x00,
            (rpm >> 8) & 0xFF, rpm & 0xFF,
            acc & 0xFF,
            (pulses >> 24) & 0xFF, (pulses >> 16) & 0xFF, (pulses >> 8) & 0xFF, pulses & 0xFF,
            0x00, 0x00, 0x6B,
        ])
        self._send(cmd)
        time.sleep_ms(1200)

    def perform(self, action_name: str):
        if action_name == "wiggle_remind":
            self.wiggle_remind()
        elif action_name == "happy_wiggle":
            self.happy_wiggle()
        elif action_name == "gentle_tilt":
            self.gentle_tilt()
        elif action_name == "look_center":
            self.look_center()
        elif action_name == "sleep_pose":
            self.sleep_pose()
        elif action_name == "turn_left":
            self.turn_left()
        elif action_name == "turn_right":
            self.turn_right()
        elif action_name == "spin_circle":
            self.spin_circle()


# ==============================================================================
# 六、MiniCPM 客户端（视觉 + 决策对话 + 锁声女声 TTS）
# ==============================================================================

class MiniCPMClient:
    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def analyze_scene(self, jpeg_bytes: bytes) -> dict:
        b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
        prompt = (
            "你是桌面陪伴设备的视觉感知模块。请观察画面，只输出合法 JSON，不要其他文字：\n"
            '{"present": true或false, "posture": "normal或slouching或sleeping或phone", '
            '"looks_tired": true或false, "has_cup": true或false, "brief": "15字以内客观描述画面"}'
        )
        payload = {
            "model": VISION_MODEL,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": 512,
            "temperature": 0.2,
            "stream": False,
        }
        r = requests.post(f"{self.base_url}/chat/completions", headers=self.headers, json=payload, timeout=25)
        r.raise_for_status()
        content = (r.json()["choices"][0]["message"].get("content") or "").strip()
        return extract_json(content) or {"present": False, "posture": "normal", "looks_tired": False, "has_cup": False, "brief": "未识别"}

    def decide_proactive(self, scene: dict, sit_minutes: float, just_returned: bool, can_remind: bool, mem_summary: dict) -> dict:
        system_prompt = (
            f"{PET_PERSONA}\n"
            "根据视觉状态、在座时长和长期记忆，判断是否需要主动开口提醒或打招呼。\n"
            "规则：\n"
            "1. 刚回到座位(just_returned=true)时，简短打个招呼。\n"
            "2. 允许提醒(can_remind=true)且连续在座很久、坐姿不好/趴桌、疲惫或一直在玩手机时，用一句简练得体的话提醒喝水或休息。\n"
            "3. 对方专注正常学习/工作且未到久坐时间时，不要打扰，返回 should_act=false。\n"
            "严格只输出 JSON：\n"
            '{"should_act": true或false, "action": "wiggle_remind或happy_wiggle或gentle_tilt或look_center或none", '
            '"speech": "15字以内简练口语，无废话和幼态语气词，不打扰时填空"}'
        )
        user_info = json.dumps({
            "scene": scene,
            "continuous_sit_minutes": round(sit_minutes, 1),
            "sit_remind_threshold_minutes": SIT_REMIND_MINUTES,
            "just_returned": just_returned,
            "can_remind": can_remind,
            "memory": mem_summary,
        }, ensure_ascii=False)
        payload = {
            "model": CHAT_MODEL,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_info}],
            "max_tokens": 1024,
            "temperature": 0.5,
            "stream": False,
        }
        r = requests.post(f"{self.base_url}/chat/completions", headers=self.headers, json=payload, timeout=25)
        r.raise_for_status()
        content = (r.json()["choices"][0]["message"].get("content") or "").strip()
        return extract_json(content) or {"should_act": False, "action": "none", "speech": ""}

    def chat_with_text(self, user_text: str, last_scene: dict, mem_summary: dict, active_reminders: list) -> dict:
        system_prompt = (
            f"{PET_PERSONA}\n"
            "请结合最近桌面画面描述、长期记忆和当前待办闹钟，给出简练、自然、有分寸的回复。\n"
            "当用户让你转动身体/控制电机时，直接执行并在 action 里填对应动作（不要说自己不能控电机）：\n"
            "- 左转/向左看：turn_left\n- 右转/向右看：turn_right\n- 回正/看前面：look_center\n"
            "- 转一圈/旋转一圈：spin_circle\n- 轻快摇摆：happy_wiggle\n- 摇头：wiggle_remind\n- 微微偏头：gentle_tilt\n"
            "如果用户是在定提醒/闹钟，填写 add_reminder。\n"
            "如果用户提到名字、喜好、作息等值得记住的信息，填写 new_memory 或 set_user_name。\n"
            "严格只输出一段合法 JSON：\n"
            "{\n"
            '  "speech": "20字以内简练口语回复，无废话和幼态语气词",\n'
            '  "action": "happy_wiggle或gentle_tilt或wiggle_remind或look_center或turn_left或turn_right或spin_circle或none",\n'
            '  "set_user_name": "",\n'
            '  "new_memory": "",\n'
            '  "add_reminder": {"delay_minutes": 0, "at_time": "", "content": ""},\n'
            '  "clear_reminders": false\n'
            "}"
        )
        ctx_text = json.dumps({"memory": mem_summary, "active_reminders": active_reminders, "latest_desk_scene": last_scene}, ensure_ascii=False)
        payload = {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"上下文：{ctx_text}\n用户说：{user_text}"},
            ],
            "max_tokens": 256,
            "temperature": 0.4,
            "stream": False,
        }
        t0 = pytime.time()
        r = requests.post(f"{self.base_url}/chat/completions", headers=self.headers, json=payload, timeout=20)
        if r.status_code != 200:
            print(f"[Chat] 接口返回 {r.status_code}: {r.text}")
            return {}
        print(f"[计时] 大脑回复耗时: {pytime.time() - t0:.2f}s")
        content = (r.json()["choices"][0]["message"].get("content") or "").strip()
        return extract_json(content)

    def _post_tts(self, payload: dict):
        return requests.post(f"{self.base_url}/audio/speech", headers=self.headers, json=payload, timeout=30)

    def _play_wav_file(self, wav_path: str):
        duration_sec = 1.5
        try:
            with open(wav_path, "rb") as f:
                hdr = f.read(64)
            data_pos = hdr.find(b"data")
            if data_pos != -1:
                channels, sample_rate = struct.unpack("<HI", hdr[22:28])
                data_size = os.path.getsize(wav_path) - (data_pos + 8)
                if sample_rate > 0 and channels > 0:
                    duration_sec = max(0.3, data_size / float(sample_rate * channels * 2))
        except Exception:
            pass
        player = audio.Player(wav_path)
        player.volume(SPEAKER_VOLUME)
        player.play()
        time.sleep_ms(int((duration_sec + 0.3) * 1000))

    def speak_female(self, text: str, cache_key: str = ""):
        text = (text or "").strip()
        if not text:
            return

        # 常用短句命中本地缓存，0 毫秒秒回
        cache_path = f"/root/pet_cache_{cache_key}.wav" if cache_key else ""
        if cache_path and os.path.exists(cache_path):
            print(f"[TTS·秒回缓存] {text}")
            self._play_wav_file(cache_path)
            return

        payload = {
            "model": TTS_MODEL,
            "voice": "default",
            "input": f"{FEMALE_VOICE_STYLE}{text}",
            "response_format": "wav",
            "stream": False,
        }
        used_ref = False
        if REF_VOICE_WAV and os.path.exists(REF_VOICE_WAV):
            try:
                with open(REF_VOICE_WAV, "rb") as rf:
                    ref_b64 = base64.b64encode(rf.read()).decode("utf-8")
                payload["ref_audio"] = f"data:audio/wav;base64,{ref_b64}"
                if REF_VOICE_TEXT:
                    payload["ref_text"] = REF_VOICE_TEXT
                payload["input"] = text
                used_ref = True
            except Exception as e:
                print(f"[TTS] 读取参考音频失败: {e}")

        print(f"[TTS{'·锁声' if used_ref else ''}] {text}")
        r = self._post_tts(payload)
        if r.status_code != 200 and used_ref:
            print(f"[TTS] 锁声参数被平台拒绝({r.status_code})，回退固定风格词")
            payload.pop("ref_audio", None)
            payload.pop("ref_text", None)
            payload["input"] = f"{FEMALE_VOICE_STYLE}{text}"
            r = self._post_tts(payload)

        if r.status_code != 200:
            print(f"[TTS] 请求失败 {r.status_code}: {r.text}")
            return

        raw = r.content
        ct = r.headers.get("Content-Type", "")
        audio_bytes = b""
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
                except Exception:
                    continue
                chunk_b64 = obj.get("audio") or obj.get("delta")
                if isinstance(chunk_b64, str):
                    audio_bytes += base64.b64decode(chunk_b64)
        else:
            audio_bytes = raw

        if audio_bytes[:4] != b"RIFF" or len(audio_bytes) <= 44:
            print("[TTS] 未收到有效 WAV 音频")
            return

        buf = bytearray(audio_bytes)
        buf[4:8] = struct.pack("<I", len(buf) - 8)
        data_pos = buf.find(b"data")
        duration_sec = 2.0
        if data_pos != -1:
            data_size = len(buf) - (data_pos + 8)
            buf[data_pos + 4 : data_pos + 8] = struct.pack("<I", data_size)
            channels, sample_rate = struct.unpack("<HI", buf[22:28])
            if sample_rate > 0 and channels > 0:
                duration_sec = data_size / float(sample_rate * channels * 2)

        wav_path = cache_path if cache_path else "/root/pet_say.wav"
        with open(wav_path, "wb") as f:
            f.write(buf)

        if AUTO_LOCK_FIRST_VOICE and REF_VOICE_WAV and not os.path.exists(REF_VOICE_WAV) and duration_sec >= 1.0:
            try:
                with open(REF_VOICE_WAV, "wb") as rf:
                    rf.write(buf)
                print(f"[TTS] 已自动锁定专属声线到 {REF_VOICE_WAV}（删掉该文件重启可重抽）")
            except Exception:
                pass

        self._play_wav_file(wav_path)


# ==============================================================================
# 七、松果 V3.0 主控
# ==============================================================================

class DeskPetV3:
    def __init__(self):
        try:
            if app.get_sys_config_kv("npu", "ai_isp") != "0":
                app.set_sys_config_kv("npu", "ai_isp", "0")
                print("[System] 已关闭 AI ISP")
        except Exception:
            pass

        self.motor = EmmV5Motor(enabled=MOTOR_ENABLED)
        self.ai = MiniCPMClient(BASE_URL, API_KEY)
        self.memory = MemoryStore()
        self.reminders = ReminderManager()
        self.cam = camera.Camera(640, 480)

        # 加载本地 SenseVoice 离线语音识别
        self.asr_engine = None
        sv_mud = "/root/models/sensevoice-maixcam2/model.mud"
        if os.path.exists(sv_mud):
            try:
                from maix import sensevoice
                self.asr_engine = sensevoice.Sensevoice(model=sv_mud, stream=False)
                self.asr_engine.start()
                if self.asr_engine.is_ready(block=True):
                    print("[ASR] 已加载本地 SenseVoice 离线语音识别")
            except Exception as e:
                print(f"[ASR] SenseVoice 加载失败: {e}")
                self.asr_engine = None

        # 初始化麦克风
        self.recorder = None
        if ENABLE_VOICE_CHAT:
            try:
                self.recorder = audio.Recorder(sample_rate=16000, format=audio.Format.FMT_S16_LE, channel=1)
                self.recorder.volume(MIC_VOLUME)
                print(f"[Audio] 麦克风就绪 (增益={MIC_VOLUME}, 启用动态自适应底噪降噪)")
            except Exception as e:
                print(f"[Audio] 麦克风初始化失败: {e}")

        # 加载本地人脸检测模型
        self.face_detector = None
        if ENABLE_LOCAL_FACE_TRACK:
            for model_path, kind in (("/root/models/yolov8n_face.mud", "yolov8"), ("/root/models/yolo11s_face.mud", "yolo11")):
                if os.path.exists(model_path):
                    try:
                        self.face_detector = nn.YOLOv8(model=model_path) if kind == "yolov8" else nn.YOLO11(model=model_path)
                        print(f"[Vision] 已加载人脸模型: {model_path}，开启锁定跟踪")
                        break
                    except Exception as e:
                        print(f"[Vision] 加载 {model_path} 失败: {e}")

        # 状态
        self.present = False
        self.present_since = None
        self.absent_since = pytime.time()
        self.last_remind_ts = 0.0
        self.last_vision_ts = 0.0
        self.last_sit_save_ts = pytime.time()
        self.last_rms_log_ts = 0.0
        self.last_track_log_ts = 0.0
        self.sleeping = False
        self.last_scene = {"brief": "刚启动"}

        # 唤醒对话窗口截止时间戳
        self.active_chat_until = 0.0

        # VAD 缓冲与动态环境底噪跟踪
        self.noise_floor = 250.0
        self.vad_recording = False
        self.vad_chunks = []
        self.vad_pre_chunk = b""
        self.vad_start_ts = 0.0
        self.vad_last_voice_ts = 0.0

    def _calibrate_noise_floor(self):
        """开机先采样 1.2 秒测出当前房间环境底噪，避免风扇/杂音一直触发录音"""
        if self.recorder is None:
            return
        print("[Audio] 正在校准环境底噪（请保持 1 秒安静）...")
        samples = []
        for _ in range(6):
            try:
                pcm = self.recorder.record(200)
                if pcm:
                    samples.append(calc_pcm16_rms(pcm))
            except Exception:
                pass
        if samples:
            self.noise_floor = sum(samples) / len(samples)
        thr = max(VAD_MIN_RMS, self.noise_floor * VAD_NOISE_MULT + 120)
        print(f"[Audio] 底噪校准完成：环境底噪={int(self.noise_floor)}，自动触发阈值={int(thr)}")

    def _speak_safe(self, text: str, cache_key: str = ""):
        self.vad_recording = False
        self.vad_chunks = []
        self.vad_pre_chunk = b""
        self.ai.speak_female(text, cache_key=cache_key)
        time.sleep_ms(250)

    def _track_face_local(self, img):
        if self.face_detector is None or self.vad_recording:
            return
        # 电机刚动完 0.25s 内不重复发指令，避免震荡
        if (pytime.time() - self.motor.last_move_ts) < 0.25:
            return
        try:
            objs = self.face_detector.detect(img, conf_th=0.45, iou_th=0.45)
            if not objs:
                return
            face = max(objs, key=lambda o: o.w * o.h)
            cx = face.x + face.w / 2.0
            offset_ratio = (cx - img.width() / 2.0) / (img.width() / 2.0)
            if abs(offset_ratio) > FACE_DEADBAND_RATIO:
                sign = -1.0 if FACE_TRACK_INVERT else 1.0
                step_deg = sign * offset_ratio * FACE_TRACK_GAIN
                target = self.motor.current_angle + step_deg
                self.motor.move_to(target, rpm=50, acc=12, wait=False)
                now = pytime.time()
                if now - self.last_track_log_ts >= 1.5:
                    print(f"[Track] 锁定人脸 cx={int(cx)}, 偏移={offset_ratio:+.2f} -> 转到 {self.motor.current_angle:+.1f}°")
                    self.last_track_log_ts = now
        except Exception as e:
            now = pytime.time()
            if now - self.last_track_log_ts >= 3.0:
                print(f"[Track 异常] {e}")
                self.last_track_log_ts = now

    def _check_due_reminders(self):
        for item in self.reminders.pop_due_reminders():
            content = item.get("content", "预设事项")
            print(f"\n[闹钟触发] {item.get('time_str')} -> {content}")
            self.sleeping = False
            self.motor.look_center()
            self.motor.wiggle_remind()
            name = self.memory.data.get("user_name")
            prefix = f"{name}，" if name else ""
            self._speak_safe(f"{prefix}时间到了，记得{content}。")

    def _poll_voice_vad(self, img):
        if self.recorder is None:
            return
        try:
            pcm = self.recorder.record(200)
        except Exception as e:
            print(f"[Audio 录音异常] {e}")
            return
        if not pcm:
            return

        rms = calc_pcm16_rms(pcm)
        now = pytime.time()
        start_thr = max(VAD_MIN_RMS, self.noise_floor * VAD_NOISE_MULT + 120)
        keep_thr = max(VAD_MIN_RMS * 0.75, self.noise_floor * 1.5 + 80)

        # 未录音时平滑更新环境底噪（如果 rms 没超过触发线，说明是环境底噪）
        if not self.vad_recording and rms < start_thr:
            self.noise_floor = self.noise_floor * 0.90 + rms * 0.10

        # 每 3 秒打印一次环境音量和动态阈值
        if not self.vad_recording and (now - self.last_rms_log_ts) >= 3.0:
            state_str = "对话中" if now < self.active_chat_until else "待机(喊松果唤醒)"
            print(f"[MIC 监测] {state_str} | 当前={int(rms)} 底噪={int(self.noise_floor)} 自动阈值={int(start_thr)}")
            self.last_rms_log_ts = now

        if not self.vad_recording:
            if rms >= start_thr:
                print(f"\n[VAD] 检测到人声 (RMS={int(rms)} >= 阈值{int(start_thr)})，开始录音...")
                self.vad_recording = True
                self.vad_chunks = [self.vad_pre_chunk, pcm] if self.vad_pre_chunk else [pcm]
                self.vad_start_ts = now
                self.vad_last_voice_ts = now
            else:
                self.vad_pre_chunk = pcm
        else:
            self.vad_chunks.append(pcm)
            if rms >= keep_thr:
                self.vad_last_voice_ts = now
            dur = now - self.vad_start_ts
            silence = now - self.vad_last_voice_ts
            if silence >= VAD_SILENCE_SEC or dur >= VAD_MAX_RECORD_SEC:
                self.vad_recording = False
                full_pcm = b"".join(self.vad_chunks)
                self.vad_chunks = []
                if dur < VAD_MIN_RECORD_SEC:
                    return
                self._handle_voice_dialogue(full_pcm)

    def _handle_voice_dialogue(self, pcm_bytes: bytes):
        if self.asr_engine is None:
            print("[ASR] 未加载 SenseVoice，跳过识别")
            return

        wav_path = "/root/user_say.wav"
        with open(wav_path, "wb") as f:
            f.write(pcm16_to_wav_bytes(pcm_bytes, sample_rate=16000, channels=1))

        try:
            raw_heard = (self.asr_engine.refer(path=wav_path) or "").strip()
            heard = re.sub(r"<\|[^|]+\|>", "", raw_heard).strip()
        except Exception as e:
            print(f"[ASR 异常] {e}")
            return

        if len(heard) < 1:
            return

        now = pytime.time()
        in_active_window = now < self.active_chat_until
        woken, rest_text = check_wake_word(heard)

        # 未在对话窗口内且未喊“松果” -> 忽略，不打扰
        if not in_active_window and not woken:
            print(f"[待机忽略] 听到 '{heard}'（未含唤醒词“{PET_NAME}”）")
            return

        print(f"[ASR 有效指令] '{heard}'")
        self.sleeping = False

        # 检查是否要求结束对话
        if any(sw in heard for sw in SLEEP_WORDS):
            self.active_chat_until = 0.0
            self.motor.gentle_tilt()
            self._speak_safe("好的，有事再叫我。", cache_key="bye")
            return

        # 刷新 30 秒连续对话窗口
        self.active_chat_until = pytime.time() + CONVERSATION_ACTIVE_SEC

        # 如果只喊了“松果”没说具体内容（走本地缓存 0 毫秒秒回）
        if woken and len(rest_text) < 2:
            self.motor.gentle_tilt()
            self._speak_safe("我在。", cache_key="wozai")
            return

        query_text = rest_text if woken and rest_text else heard
        res = self.ai.chat_with_text(
            user_text=query_text,
            last_scene=self.last_scene,
            mem_summary=self.memory.summary_for_prompt(),
            active_reminders=self.reminders.list_brief(),
        )
        print("[Brain 决策]", res)

        if res.get("set_user_name"):
            self.memory.set_user_name(res["set_user_name"])
        if res.get("new_memory"):
            self.memory.add_fact(res["new_memory"])
        if res.get("clear_reminders"):
            self.reminders.clear_all()

        rem = res.get("add_reminder") or {}
        if isinstance(rem, dict) and rem.get("content"):
            try:
                if float(rem.get("delay_minutes") or 0) > 0:
                    self.reminders.add_by_delay(float(rem["delay_minutes"]), rem["content"])
                elif ":" in (rem.get("at_time") or "") or "：" in (rem.get("at_time") or ""):
                    self.reminders.add_by_clock(rem["at_time"], rem["content"])
            except Exception as e:
                print(f"[Reminder] 时间解析失败: {e}")

        action = res.get("action", "none")
        if action and action != "none":
            self.motor.perform(action)

        speech = (res.get("speech") or "").strip()
        if speech:
            self._speak_safe(speech)
            self.memory.add_dialogue(query_text, speech)

        # 说完再续 30 秒对话窗口
        self.active_chat_until = pytime.time() + CONVERSATION_ACTIVE_SEC

    def _run_cloud_proactive_check(self, img):
        now = pytime.time()
        print("\n[Proactive] 定时视觉巡检中...")
        jpeg_bytes = img.to_jpeg(quality=75).to_bytes()
        try:
            scene = self.ai.analyze_scene(jpeg_bytes)
            self.last_scene = scene
            print("[Vision 结果]", scene)
        except Exception as e:
            print(f"[Vision 异常] {e}")
            return

        is_present = bool(scene.get("present", False))
        just_returned = False
        if is_present:
            if not self.present:
                if (now - self.absent_since) >= 60:
                    just_returned = True
                self.present = True
                self.present_since = now
                self.last_sit_save_ts = now
                if self.sleeping:
                    self.sleeping = False
                    self.motor.look_center()
            else:
                delta_min = (now - self.last_sit_save_ts) / 60.0
                if delta_min >= 1.0:
                    self.memory.add_sit_minutes(delta_min)
                    self.last_sit_save_ts = now
            sit_minutes = (now - (self.present_since or now)) / 60.0
        else:
            if self.present:
                self.present = False
                self.present_since = None
                self.absent_since = now
            if (now - self.absent_since) > 600 and not self.sleeping:
                print("[State] 长时间无人，转头休眠")
                self.sleeping = True
                self.motor.sleep_pose()
            return

        can_remind = (now - self.last_remind_ts) >= REMIND_COOLDOWN_SEC
        try:
            decision = self.ai.decide_proactive(scene, sit_minutes, just_returned, can_remind, self.memory.summary_for_prompt())
            print("[Brain 决策]", decision)
        except Exception as e:
            print(f"[Brain 异常] {e}")
            return

        if decision.get("should_act") and decision.get("speech"):
            self.motor.perform(decision.get("action", "wiggle_remind"))
            self._speak_safe(decision["speech"])
            self.last_remind_ts = pytime.time()
            self.memory.inc_reminds()

    def run(self):
        print(f"\n=== {PET_NAME} V3.0 启动中 ===")
        self.motor.happy_wiggle()
        self._speak_safe(f"嗨，我是{PET_NAME}", cache_key="hello")
        self._calibrate_noise_floor()
        self.last_vision_ts = pytime.time() - VISION_CHECK_INTERVAL_SEC + 10

        try:
            while not app.need_exit():
                img = self.cam.read()
                if img is None:
                    time.sleep_ms(50)
                    continue

                self._check_due_reminders()
                self._track_face_local(img)
                self._poll_voice_vad(img)

                now = pytime.time()
                if not self.vad_recording and now >= self.active_chat_until and (now - self.last_vision_ts) >= VISION_CHECK_INTERVAL_SEC:
                    self.last_vision_ts = now
                    self._run_cloud_proactive_check(img)
        except KeyboardInterrupt:
            print("\n收到退出信号，松果准备休息...")
        finally:
            if self.asr_engine is not None:
                try:
                    self.asr_engine.stop()
                except Exception:
                    pass
            self.motor.stop_now()
            self.motor.look_center()
            print("已安全退出。")


if __name__ == "__main__":
    pet = DeskPetV3()
    pet.run()
