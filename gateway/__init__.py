"""Office AI gateway: an OpenAI-compatible service on top of the Mac pipeline.

Layers, from the outside in:

- `server` / `openai_api`: HTTP, OpenAI request and response shapes.
- `auth`, `audit`: team keys, quotas and a hash-chained audit log.
- `scheduler`, `sessions`: a priority queue and one session per answer,
  which owns the committed tokens.
- `runner`: runs a session on an engine and fails over when a Mac leaves.
- `membership`, `placement`: which Macs are alive and who holds which layers.
- `engine`: the engine interface, plus `mlx_engine` for the real Macs.

Everything except `mlx_engine` is stdlib only and runs without MLX, so the
gateway logic is tested on any machine.
"""
