"""Byte-exact model of the real Nano <-> STM32 serial protocol (v2).

Facts copied from the real firmware/docs:
  licheeRV-nano-greenTarget/docs/UART_PROTOCOL_V2_DESIGN.md, src/uart_frame.h,
  dart_mcu_uart/include/v2_protocol.h.

  A5 5A | LEN | SEQ | CMD | PAYLOAD(LEN) | CRC_L CRC_H      (little endian)
  CRC-16/CCITT-FALSE over offsets 2 .. 4+LEN (LEN, SEQ, CMD, payload).

  CMD 0x01, LEN 0x15 (28 bytes)  Nano -> STM32 : vision target, 50 Hz
  CMD 0x02, LEN 0x1A (33 bytes)  STM32 -> Nano : attitude / state, 100 Hz

The real protocol has NO fin/servo command in either direction. For the
simulation only, two extra commands carry fin deflections; they follow the
frame rules above and the unimplemented "TAG 0x03" proposal (4 x int16):

  CMD 0x03, LEN 0x0A  upper -> lower : dt_ms(u16) + 4 x int16 deflection, 0.01 deg
  CMD 0x04, LEN 0x11  lower -> upper : ack SEQ(u8) + 4 x int16 clamped target
                                       + 4 x int16 current servo angle

Nothing here talks to hardware. `python uart_v2_frames.py --selftest` checks the
CRC and both documented example frames.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import struct

HEAD = b'\xA5\x5A'
OVERHEAD = 7
CMD_TARGET, LEN_TARGET = 0x01, 0x15
CMD_MCU, LEN_MCU = 0x02, 0x1A
CMD_SERVO, LEN_SERVO = 0x03, 0x0A      # simulation-only extension
CMD_SERVO_ACK, LEN_SERVO_ACK = 0x04, 0x11  # simulation-only extension
VALID_LEN = {LEN_TARGET: CMD_TARGET, LEN_MCU: CMD_MCU, LEN_SERVO: CMD_SERVO, LEN_SERVO_ACK: CMD_SERVO_ACK}
DEG_SCALE = 100  # int16 units per degree in the servo extension


def crc16(data):
    """CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, not reflected."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def build(cmd, seq, payload):
    length = len(payload)
    if VALID_LEN.get(length) != cmd:
        raise ValueError(f'unsupported CMD/LEN combination {cmd:#04x}/{length}')
    if not 0 <= seq <= 255:
        raise ValueError('seq must be 0..255')
    body = bytes([length, seq, cmd]) + payload
    return HEAD + body + struct.pack('<H', crc16(body))


def clamp_deg(degrees, limit_deg):
    return max(-limit_deg, min(limit_deg, float(degrees)))


def to_units(degrees, limit_deg):
    return [int(round(clamp_deg(value, limit_deg) * DEG_SCALE)) for value in degrees]


def from_units(values):
    return [value / DEG_SCALE for value in values]


def encode_servo(seq, dt_ms, deflection_deg, limit_deg=180.):
    """Fin deflection relative to the neutral position, degrees, four channels."""
    return build(CMD_SERVO, seq, struct.pack('<H4h', int(dt_ms), *to_units(deflection_deg, limit_deg)))


def decode_servo(payload):
    dt_ms, *units = struct.unpack('<H4h', payload)
    return dict(dt_ms=dt_ms, deflection_deg=from_units(units))


def encode_servo_ack(seq, target_deg, actual_deg):
    return build(CMD_SERVO_ACK, seq, struct.pack('<B4h4h', seq, *to_units(target_deg, 180.), *to_units(actual_deg, 180.)))


def decode_servo_ack(payload):
    ack, *units = struct.unpack('<B4h4h', payload)
    return dict(ack=ack, target_deg=from_units(units[:4]), actual_deg=from_units(units[4:]))


def encode_target(seq, detected, yaw, pitch, vyaw, vpitch, dist):
    """The real Nano -> STM32 frame (documented example: SEQ 7 -> CRC 0x8E42)."""
    return build(CMD_TARGET, seq, struct.pack('<B5f', 1 if detected else 0, yaw, pitch, vyaw, vpitch, dist))


def decode_mcu(payload):
    """The real STM32 -> Nano frame."""
    state, flags, roll, pitch, yaw, gx, gy, gz = struct.unpack('<BB6f', payload)
    return dict(state=state, flags=flags, roll=roll, pitch=pitch, yaw=yaw, gx=gx, gy=gy, gz=gz)


def corrupt(frame, rng):
    """Flip one random bit outside the frame head, as a line error would."""
    index = int(rng.integers(2, len(frame)))
    return frame[:index] + bytes([frame[index] ^ (1 << int(rng.integers(0, 8)))]) + frame[index + 1:]


class FrameParser:
    """Byte stream -> frames, with the real receiver's resync rule:
    a bad CRC or bad LEN drops ONE byte and the search for A5 5A continues,
    so a damaged frame never takes the next valid frame with it.
    """
    def __init__(self):
        self.buffer = b''
        self.crc_errors = 0
        self.len_errors = 0
        self.resync_bytes = 0

    def feed(self, data):
        self.buffer += bytes(data)
        frames = []
        position = 0
        while True:
            start = self.buffer.find(HEAD, position)
            if start < 0 or len(self.buffer) - start < 5:
                break
            length = self.buffer[start + 2]
            total = length + OVERHEAD
            if length not in VALID_LEN:
                self.len_errors += 1
                self.resync_bytes += 1
                position = start + 1
                continue
            if len(self.buffer) - start < total:
                break
            frame = self.buffer[start:start + total]
            crc = struct.unpack('<H', frame[-2:])[0]
            if crc != crc16(frame[2:-2]):
                self.crc_errors += 1
                self.resync_bytes += 1
                position = start + 1
                continue
            frames.append((frame[4], frame[3], frame[5:-2]))
            position = start + total
        self.buffer = self.buffer[position:]
        return frames


def selftest():
    assert crc16(b'123456789') == 0x29B1, 'CRC standard vector'
    frame = encode_target(7, True, 12.34, 5.67, 45.20, -12.30, 3.456)
    assert frame.hex() == 'a55a150701' '01a4704541a470b540cdcc3442cdcc44c11b2f5d40428e', frame.hex()
    heartbeat = encode_target(8, False, 0., 0., 0., 0., -1.0)
    assert heartbeat[-2:] == b'\x99\x7C' and len(heartbeat) == 28, heartbeat.hex(' ')
    assert build(CMD_MCU, 9, bytes(LEN_MCU))[:5] == b'\xA5\x5A\x1A\x09\x02'
    servo = encode_servo(12, 10, [12, -12, 45.123, 0], limit_deg=30)
    assert len(servo) == LEN_SERVO + OVERHEAD and decode_servo(servo[5:-2])['deflection_deg'] == [12.0, -12.0, 30.0, 0.0]
    ack = decode_servo_ack(encode_servo_ack(12, [1, 2, 3, 4], [0.5, -0.25, 0, 30])[5:-2])
    assert ack == dict(ack=12, target_deg=[1.0, 2.0, 3.0, 4.0], actual_deg=[0.5, -0.25, 0.0, 30.0])
    parser = FrameParser()
    import numpy as np
    rng = np.random.default_rng(0)
    stream = b'\x00\xA5' + corrupt(servo, rng) + servo + heartbeat[:9]
    assert parser.feed(stream) == [(CMD_SERVO, 12, servo[5:-2])]
    assert parser.crc_errors == 1 and parser.buffer == heartbeat[:9], (parser.crc_errors, parser.len_errors, parser.buffer.hex())
    assert parser.feed(heartbeat[9:])[0][:2] == (CMD_TARGET, 8)
    print('PASS uart_v2_frames selftest: CRC vector, documented 28-byte frames, servo extension, resync after corruption')
    return 0


if __name__ == '__main__':
    import sys
    raise SystemExit(selftest() if '--selftest' in sys.argv else 0)
