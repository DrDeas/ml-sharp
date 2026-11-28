"""Contains a writer for the compact SPZ Gaussian splat format.

SPZ (https://github.com/nianticlabs/spz) stores each Gaussian in 20 bytes of
fixed-point values and gzips the result, which makes a file several times smaller
than the equivalent .ply. The rounding is lossy:

    positions      24 bit fixed point per axis (a fraction of a millimetre)
    opacity        8 bit
    color          8 bit per channel over a range wider than [0, 1], so roughly
                   7 bit of usable precision
    scales         8 bit in log space (steps of about 6%)
    rotation       10 bit per component (smallest-three encoding)

The number of Gaussians is unchanged, except that Gaussians whose opacity rounds
to zero, which no renderer would draw, are left out.
"""

from __future__ import annotations

import gzip
import logging
import struct
from pathlib import Path

import numpy as np
from plyfile import PlyData

LOGGER = logging.getLogger(__name__)

SPZ_MAGIC = 0x5053474E  # "NGSP"
SPZ_VERSION = 3
COLOR_SCALE = 0.15
MAX_FRACTIONAL_BITS = 12
FIXED_LIMIT = (1 << 23) - 1


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _pack_quaternions(quaternions_xyzw: np.ndarray) -> np.ndarray:
    """Pack unit quaternions with the smallest-three encoding (4 bytes each)."""
    norms = np.linalg.norm(quaternions_xyzw, axis=1, keepdims=True)
    q = quaternions_xyzw / np.where(norms > 0, norms, 1.0)
    q[norms[:, 0] == 0] = (0.0, 0.0, 0.0, 1.0)

    rows = np.arange(len(q))
    largest = np.abs(q).argmax(axis=1)
    negate = q[rows, largest] < 0

    packed = largest.astype(np.uint32)
    for component in range(4):
        keep = largest != component
        value = q[:, component]
        sign = ((value < 0) ^ negate).astype(np.uint32)
        magnitude = np.floor(511.0 * (np.abs(value) / np.sqrt(0.5)) + 0.5).astype(np.uint32)
        magnitude = np.minimum(magnitude, 511)
        packed = np.where(keep, (packed << 10) | (sign << 9) | magnitude, packed)
    return packed.astype("<u4").view(np.uint8).reshape(-1, 4)


def write_spz(
    path: Path,
    positions: np.ndarray,
    sh_dc: np.ndarray,
    opacity_logits: np.ndarray,
    log_scales: np.ndarray,
    quaternions_wxyz: np.ndarray,
    drop_invisible: bool = True,
) -> int:
    """Write Gaussians to an SPZ file.

    The inputs use the conventions of 3DGS .ply files: positions in the OpenCV
    frame (x right, y down, z forward), degree-0 spherical harmonics, opacity
    logits, log scales and (w, x, y, z) quaternions. SPZ stores its data in a
    right-up-back frame, so the Gaussians are turned half a revolution about the
    x axis on the way out.

    Args:
        path: Where to write the file.
        positions: Array of shape [N, 3].
        sh_dc: Degree-0 spherical harmonics of shape [N, 3].
        opacity_logits: Array of shape [N].
        log_scales: Array of shape [N, 3].
        quaternions_wxyz: Array of shape [N, 4].
        drop_invisible: Leave out Gaussians whose opacity rounds to zero.

    Returns:
        The number of Gaussians written.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    sh_dc = np.asarray(sh_dc, dtype=np.float64).reshape(-1, 3)
    opacity_logits = np.asarray(opacity_logits, dtype=np.float64).reshape(-1)
    log_scales = np.asarray(log_scales, dtype=np.float64).reshape(-1, 3)
    quaternions_wxyz = np.asarray(quaternions_wxyz, dtype=np.float64).reshape(-1, 4)

    alphas = _to_uint8(255.0 / (1.0 + np.exp(-opacity_logits)))
    keep = np.isfinite(positions).all(axis=1)
    if drop_invisible:
        keep &= alphas > 0
    positions, sh_dc, alphas = positions[keep], sh_dc[keep], alphas[keep]
    log_scales, quaternions_wxyz = log_scales[keep], quaternions_wxyz[keep]
    num_gaussians = len(positions)

    # OpenCV (right, down, forward) -> SPZ (right, up, back).
    positions = positions * np.array([1.0, -1.0, -1.0])
    w, x, y, z = quaternions_wxyz.T
    quaternions_xyzw = np.stack([x, -y, -z, w], axis=1)

    # Use as many fractional bits as the extent of the scene leaves room for.
    extent = float(np.abs(positions).max()) if num_gaussians else 0.0
    fractional_bits = MAX_FRACTIONAL_BITS
    while fractional_bits > 0 and extent * (1 << fractional_bits) > FIXED_LIMIT:
        fractional_bits -= 1
    fixed = np.rint(positions * (1 << fractional_bits))
    fixed = np.clip(fixed, -FIXED_LIMIT, FIXED_LIMIT).astype("<i4")
    position_bytes = fixed.view(np.uint8).reshape(-1, 4)[:, :3]

    header = struct.pack(
        "<IIIBBBB", SPZ_MAGIC, SPZ_VERSION, num_gaussians, 0, fractional_bits, 0, 0
    )
    body = b"".join(
        [
            header,
            np.ascontiguousarray(position_bytes).tobytes(),
            alphas.tobytes(),
            _to_uint8((sh_dc * COLOR_SCALE + 0.5) * 255.0).tobytes(),
            _to_uint8((log_scales + 10.0) * 16.0).tobytes(),
            _pack_quaternions(quaternions_xyzw).tobytes(),
        ]
    )
    Path(path).write_bytes(gzip.compress(body, compresslevel=9, mtime=0))
    return num_gaussians


def ply_to_spz(ply: Path | PlyData, path: Path, drop_invisible: bool = True) -> int:
    """Convert a 3DGS .ply (a path, or one already in memory) to an SPZ file.

    Only degree-0 color is carried over, which is all that SHARP predicts.

    Returns:
        The number of Gaussians written.
    """
    plydata = ply if isinstance(ply, PlyData) else PlyData.read(ply)
    vertices = next(element for element in plydata.elements if element.name == "vertex")
    required = ["x", "y", "z", "opacity"]
    required += [f"f_dc_{i}" for i in range(3)]
    required += [f"scale_{i}" for i in range(3)]
    required += [f"rot_{i}" for i in range(4)]
    for name in required:
        if name not in vertices:
            raise KeyError(f"Incompatible ply file: property {name} not found in ply elements.")

    def columns(*names: str) -> np.ndarray:
        return np.stack([np.asarray(vertices[name]) for name in names], axis=1)

    num_total = len(vertices["x"])
    num_written = write_spz(
        path,
        positions=columns("x", "y", "z"),
        sh_dc=columns("f_dc_0", "f_dc_1", "f_dc_2"),
        opacity_logits=np.asarray(vertices["opacity"]),
        log_scales=columns("scale_0", "scale_1", "scale_2"),
        quaternions_wxyz=columns("rot_0", "rot_1", "rot_2", "rot_3"),
        drop_invisible=drop_invisible,
    )
    LOGGER.debug("Wrote %d of %d Gaussians to %s", num_written, num_total, path)
    return num_written
