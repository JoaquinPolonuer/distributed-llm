"""The office agent: runs on every Mac, joins the pool when the Mac is on.

- `probes`: read idle time, power, memory and thermal state from macOS tools.
- `policy`: owner first. Decide what this Mac may lend right now.
- `client`: send heartbeats to the gateway and learn this Mac's role.

Stdlib only, so it installs on a fresh Mac with the system Python.
"""
