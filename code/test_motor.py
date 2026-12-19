"""
张大头 28 闭环步进电机 (Emm_V5.0) 串口独立测试脚本
用途：先单独验证 MaixCAM2 -> UART -> Emm_V5.0 通信和转向是否正常
注意：
  1. 请在 Emm_V5.0 电机背面 OLED 菜单确认：通讯协议=Emm_V5(自定义串口)、波特率=115200、地址=1、校验=0x6B、细分=16
  2. 请根据你实际接的 MaixCAM2 排针修改下面的 UART_TX_PIN / UART_RX_PIN / UART_DEV
  3. 接线：MaixCAM2 TX -> 电机 RX，MaixCAM2 RX -> 电机 TX，两板 GND 共地（3.3V TTL 电平）
"""

from maix import uart, pinmap, time, err

# ====== 请根据你的实际接线修改这里 ======
# 避开 UART0(系统日志) 和 UART4(MaixVision 通信默认占用的 A21/A22)
UART_TX_PIN = "B0"        # 改成你实际接的 TX 引脚丝印
UART_RX_PIN = "B1"        # 改成你实际接的 RX 引脚丝印
UART_TX_FUNC = "UART2_TX"  # 对应引脚的复用功能名
UART_RX_FUNC = "UART2_RX"
UART_DEV = "/dev/ttyS2"    # 对应串口设备节点 (UART1->ttyS1, UART2->ttyS2, UART3->ttyS3)
BAUDRATE = 115200
MOTOR_ADDR = 0x01
MICROSTEPS = 16            # 细分值，28 步进电机 1.8° 步距角 => 一圈 200 * 16 = 3200 脉冲
# ========================================


def init_uart():
    print("系统可用串口列表:", uart.list_devices())
    err.check_raise(pinmap.set_pin_function(UART_TX_PIN, UART_TX_FUNC), f"pinmap {UART_TX_PIN} 失败")
    err.check_raise(pinmap.set_pin_function(UART_RX_PIN, UART_RX_FUNC), f"pinmap {UART_RX_PIN} 失败")
    return uart.UART(UART_DEV, BAUDRATE)


def send_cmd(ser, cmd_bytes: bytes, label: str = ""):
    ser.write(cmd_bytes)
    time.sleep_ms(30)
    resp = ser.read()
    print(f"[{label}] 发送: {cmd_bytes.hex(' ')} | 返回: {resp.hex(' ') if resp else '无返回(请查TX/RX或波特率)'}")
    return resp


def emm_enable(ser, addr: int, enable: bool = True):
    cmd = bytes([addr, 0xF3, 0xAB, 0x01 if enable else 0x00, 0x00, 0x6B])
    return send_cmd(ser, cmd, "使能" if enable else "失能")


def emm_zero(ser, addr: int):
    cmd = bytes([addr, 0x0A, 0x6D, 0x6B])
    return send_cmd(ser, cmd, "当前位置清零")


def emm_move_relative(ser, addr: int, delta_deg: float, rpm: int = 60, acc: int = 15):
    """相对位置转动 (0xFD, raF=0x00)"""
    if abs(delta_deg) < 0.1:
        return
    direction = 0x00 if delta_deg >= 0 else 0x01  # 0x00=CW, 0x01=CCW
    pulses = int(abs(delta_deg) / 360.0 * 200 * MICROSTEPS)
    cmd = bytes([
        addr,
        0xFD,
        direction,
        (rpm >> 8) & 0xFF,
        rpm & 0xFF,
        acc & 0xFF,
        (pulses >> 24) & 0xFF,
        (pulses >> 16) & 0xFF,
        (pulses >> 8) & 0xFF,
        pulses & 0xFF,
        0x00,  # 0x00=相对位置模式
        0x00,  # 0x00=立即执行
        0x6B,  # 固定校验字节
    ])
    return send_cmd(ser, cmd, f"相对转动 {delta_deg:+.1f}° ({pulses}脉冲)")


if __name__ == "__main__":
    ser = init_uart()
    emm_enable(ser, MOTOR_ADDR, True)
    time.sleep_ms(200)
    emm_zero(ser, MOTOR_ADDR)
    time.sleep_ms(200)

    print("\n--- 开始测试转动：右转 30° -> 左转 60° -> 回正 30° ---")
    emm_move_relative(ser, MOTOR_ADDR, +30, rpm=60, acc=15)
    time.sleep_ms(1200)
    emm_move_relative(ser, MOTOR_ADDR, -60, rpm=60, acc=15)
    time.sleep_ms(1500)
    emm_move_relative(ser, MOTOR_ADDR, +30, rpm=60, acc=15)
    time.sleep_ms(1200)
    print("测试完成！")
