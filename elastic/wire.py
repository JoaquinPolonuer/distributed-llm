"""One ordered binary stream per stage and generation, over a pipe or SSH."""

import struct

import mlx.core as mx
import numpy as np

HEADER = struct.Struct("!4sIIIIIQ")
DTYPES = (mx.bfloat16, mx.float16, mx.float32)
CHUNK = 256
BLOCK = struct.Struct("!I?")  # KV length to retain, return all hidden states


def send(stream, x, rank, position, compute_ns=0):
    batch, rows, width = x.shape
    if batch != 1 or not 1 <= rows <= CHUNK:
        raise ValueError("Dimensiones de activación inválidas")
    raw = np.asarray(mx.contiguous(x).view(mx.uint8))
    stream.write(HEADER.pack(b"MLX2", rank, position, rows, width, DTYPES.index(x.dtype), compute_ns))
    stream.write(raw.tobytes())
    stream.flush()


def receive(stream, rank, position, width, expected_rows=None, *, with_time=False):
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) != HEADER.size:
        raise EOFError("Cabecera incompleta")
    magic, stage, pos, rows, dim, dtype, compute_ns = HEADER.unpack(header)
    if (magic, stage, pos, dim) != (b"MLX2", rank, position, width):
        raise ValueError("Etapa, posición o ancho de activación incorrectos")
    if not 1 <= rows <= CHUNK or dtype >= len(DTYPES):
        raise ValueError("Formato de activación inválido")
    if expected_rows is not None and expected_rows != rows:
        raise ValueError("Cantidad de tokens inesperada")
    size = rows * width * DTYPES[dtype].size
    raw = stream.read(size)
    if len(raw) != size:
        raise EOFError("Activación incompleta")
    x = mx.array(np.frombuffer(raw, dtype=np.uint8)).view(DTYPES[dtype]).reshape(1, rows, width)
    return (x, compute_ns) if with_time else x
