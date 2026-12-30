"""Minimal PNG writer/reader for 8-bit RGB frames.

Only the MuJoCo runtime environment is guaranteed to be available, so frames are
encoded by hand instead of pulling in Pillow or imageio.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import hashlib
import struct
import zlib

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_IHDR = b"IHDR"
_IDAT = b"IDAT"
_IEND = b"IEND"


def _chunk(kind, payload):
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def encode_png(rgb):
    """Encode an (H, W, 3) uint8 array as an 8-bit truecolour PNG (filter 0)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8 image, got {rgb.shape}")
    height, width, _ = rgb.shape
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None) for every scanline
        rows += rgb[y].tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"".join(
        (
            SIGNATURE,
            _chunk(_IHDR, header),
            _chunk(_IDAT, zlib.compress(bytes(rows), 6)),
            _chunk(_IEND, b""),
        )
    )


def write_png(path, rgb):
    data = encode_png(rgb)
    with open(path, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def png_header(data):
    """Return (width, height, bit_depth, colour_type, interlace) from a PNG blob."""
    if not data.startswith(SIGNATURE):
        raise ValueError("not a PNG file")
    length = struct.unpack(">I", data[8:12])[0]
    if data[12:16] != _IHDR or length != 13:
        raise ValueError("missing IHDR")
    width, height, depth, colour, _comp, _filt, interlace = struct.unpack(">IIBBBBB", data[16:29])
    return width, height, depth, colour, interlace


def _unfilter(raw, width, height, stride):
    out = bytearray()
    previous = bytearray(stride)
    offset = 0
    for _ in range(height):
        filter_type = raw[offset]
        offset += 1
        line = bytearray(raw[offset:offset + stride])
        offset += stride
        if filter_type == 0:
            pass
        elif filter_type == 1:  # Sub
            for i in range(3, stride):
                line[i] = (line[i] + line[i - 3]) & 0xFF
        elif filter_type == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + previous[i]) & 0xFF
        elif filter_type == 3:  # Average
            for i in range(stride):
                left = line[i - 3] if i >= 3 else 0
                line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif filter_type == 4:  # Paeth
            for i in range(stride):
                left = line[i - 3] if i >= 3 else 0
                up = previous[i]
                up_left = previous[i - 3] if i >= 3 else 0
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                if pa <= pb and pa <= pc:
                    predicted = left
                elif pb <= pc:
                    predicted = up
                else:
                    predicted = up_left
                line[i] = (line[i] + predicted) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter type {filter_type}")
        out += line
        previous = line
    return out


def decode_png(data):
    """Decode an 8-bit truecolour non-interlaced PNG into an (H, W, 3) uint8 array."""
    width, height, depth, colour, interlace = png_header(data)
    if (depth, colour, interlace) != (8, 2, 0):
        raise ValueError(f"unsupported PNG format depth={depth} colour={colour} interlace={interlace}")
    offset = 8
    payload = bytearray()
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        if kind == _IDAT:
            payload += body
        elif kind == _IEND:
            break
    raw = zlib.decompress(bytes(payload))
    stride = width * 3
    pixels = _unfilter(raw, width, height, stride)
    return np.frombuffer(bytes(pixels), dtype=np.uint8).reshape(height, width, 3)


def read_png(path):
    with open(path, "rb") as handle:
        return decode_png(handle.read())


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
