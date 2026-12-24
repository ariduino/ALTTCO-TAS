"""Binary TCP IPC client for Godot 4.7.2 headless multi-agent training harness."""

from __future__ import annotations

import socket
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .config import GAME_ML_DIR, GODOT_BIN
from .sync import sync_game_project

CMD_HELLO = 0
CMD_STEP = 1
CMD_RESET = 2
CMD_SNAPSHOT = 3
CMD_RESTORE = 4
CMD_CLOSE = 5

CMD_NAMES: dict[int, str] = {
    CMD_HELLO: "HELLO",
    CMD_STEP: "STEP",
    CMD_RESET: "RESET",
    CMD_SNAPSHOT: "SNAPSHOT",
    CMD_RESTORE: "RESTORE",
    CMD_CLOSE: "CLOSE",
}

FLAG_ON_FLOOR = 1
FLAG_ON_WALL = 2
FLAG_IS_FROZEN = 4
FLAG_CAN_RELEASE_JUMP = 8
FLAG_IN_FIREPLACE = 16
FLAG_FREEZE_STOPPED = 32
FLAG_COMPLETED = 64
FLAG_JUST_COMPLETED = 128


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise ConnectionError(f"Godot IPC closed after {got}/{n} bytes")
        got += chunk
    return bytes(buf)


def _unpack_states(raw: bytes) -> list[dict[str, Any]]:
    off = 0
    (n_agents,) = struct.unpack_from("<H", raw, off)
    off += 2
    states: list[dict[str, Any]] = []
    for _ in range(n_agents):
        (
            frame,
            x,
            y,
            vx,
            vy,
            flags,
            facing_dir,
            slide_dir,
            ft_left,
            coyote,
            jbuf,
            freeze_count,
            peak_speed,
            n_active,
        ) = struct.unpack_from("<IffffBbbfffHfH", raw, off)
        off += struct.calcsize("<IffffBbbfffHfH")
        active_tiles: dict[int, float] = {}
        for _k in range(n_active):
            tid, prog = struct.unpack_from("<Hf", raw, off)
            off += 6
            active_tiles[tid] = prog
        states.append(
            {
                "frame": int(frame),
                "x": float(x),
                "y": float(y),
                "vx": float(vx),
                "vy": float(vy),
                "on_floor": bool(flags & FLAG_ON_FLOOR),
                "on_wall": bool(flags & FLAG_ON_WALL),
                "is_frozen": bool(flags & FLAG_IS_FROZEN),
                "can_release_jump": bool(flags & FLAG_CAN_RELEASE_JUMP),
                "in_fireplace": bool(flags & FLAG_IN_FIREPLACE),
                "freeze_stopped": bool(flags & FLAG_FREEZE_STOPPED),
                "completed": bool(flags & FLAG_COMPLETED),
                "just_completed": bool(flags & FLAG_JUST_COMPLETED),
                "facing_dir": int(facing_dir),
                "slide_dir": int(slide_dir),
                "freeze_time_left": float(ft_left),
                "coyote_timer": float(coyote),
                "jump_buffer_timer": float(jbuf),
                "freeze_count": int(freeze_count),
                "peak_speed": float(peak_speed),
                "active_tiles": active_tiles,
            }
        )
    return states


class GodotWorker:
    """Manages one headless Godot process hosting N isolated SubViewport agents."""

    def __init__(
        self,
        num_agents: int = 4,
        worker_id: int = 0,
        timeout: float = 10.0,
        startup_timeout: float = 45.0,
        log_path: str | None = None,
    ) -> None:
        self.num_agents = num_agents
        self.worker_id = worker_id
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.log_path = log_path
        self._server: socket.socket | None = None
        self._conn: socket.socket | None = None
        self.proc: subprocess.Popen | None = None
        self._log_file = None
        self.num_mutable_tiles = 0
        self._closed = False
        self._started_at: float = time.monotonic()
        self._last_cmd: str = "INIT"
        self._last_cmd_at: float = self._started_at
        self._stderr_lines: deque[str] = deque(maxlen=80)
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._start()

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    with self._stderr_lock:
                        self._stderr_lines.append(text)
        except Exception:
            pass

    def stderr_tail(self, max_lines: int = 20) -> str:
        if self.log_path:
            p = Path(self.log_path)
            if p.exists():
                try:
                    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                    return "\n".join(lines[-max_lines:])
                except Exception:
                    return ""
        with self._stderr_lock:
            return "\n".join(list(self._stderr_lines)[-max_lines:])

    def diagnostics(self) -> dict[str, Any]:
        """Return structured runtime diagnostics for respawn / hang root-causing."""
        now = time.monotonic()
        pid = self.proc.pid if self.proc is not None else None
        exit_code = self.proc.poll() if self.proc is not None else None
        return {
            "worker_id": self.worker_id,
            "pid": pid,
            "exit_code": exit_code,
            "last_cmd": self._last_cmd,
            "last_cmd_age_s": round(now - self._last_cmd_at, 3),
            "elapsed_s": round(now - self._started_at, 3),
            "stderr_tail": self.stderr_tail(20),
        }

    def _start(self) -> None:
        sync_game_project(force=False)
        self._started_at = time.monotonic()
        self._last_cmd = "CONNECT"
        self._last_cmd_at = self._started_at
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(self.startup_timeout)
        port = srv.getsockname()[1]
        self._server = srv

        cmd = [
            GODOT_BIN,
            "--headless",
            "--fixed-fps",
            "60",
            "--path",
            str(GAME_ML_DIR),
            "--scene",
            "res://tas/train_harness.tscn",
            "--",
            "--port",
            str(port),
            "--agents",
            str(self.num_agents),
        ]
        if self.log_path:
            self._log_file = open(self.log_path, "w", encoding="utf-8")
            stdout_dest = self._log_file
            stderr_dest = subprocess.STDOUT
        else:
            stdout_dest = subprocess.DEVNULL
            stderr_dest = subprocess.PIPE

        self.proc = subprocess.Popen(cmd, stdout=stdout_dest, stderr=stderr_dest)
        if self.proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self.proc.stderr,),
                daemon=True,
            )
            self._stderr_thread.start()
        try:
            conn, _addr = srv.accept()
        except TimeoutError as exc:
            time.sleep(0.05)
            err_msg = self.stderr_tail(20)[:1000]
            self.close()
            raise RuntimeError(
                f"GodotWorker {self.worker_id} timed out waiting for IPC connect. {err_msg}"
            ) from exc

        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(self.timeout)
        self._conn = conn
        srv.close()
        self._server = None

        # Handshake
        self._send(CMD_HELLO, b"")
        hello = _recv_exact(self._conn, 4)
        n_ag, n_mut = struct.unpack("<HH", hello)
        self.num_agents = n_ag
        self.num_mutable_tiles = n_mut

    def _send(self, cmd: int, payload: bytes) -> None:
        assert self._conn is not None
        self._last_cmd = CMD_NAMES.get(cmd, f"CMD_{cmd}")
        self._last_cmd_at = time.monotonic()
        hdr = struct.pack("<BI", cmd, len(payload))
        self._conn.sendall(hdr + payload)

    def _recv_frame(self) -> bytes:
        assert self._conn is not None
        (plen,) = struct.unpack("<I", _recv_exact(self._conn, 4))
        return _recv_exact(self._conn, plen)

    def reset(self, agent_ids: list[int] | None = None) -> list[dict[str, Any]]:
        if agent_ids is None:
            agent_ids = list(range(self.num_agents))
        payload = struct.pack(f"<H{len(agent_ids)}H", len(agent_ids), *agent_ids)
        self._send(CMD_RESET, payload)
        return _unpack_states(self._recv_frame())

    def step(self, actions: list[int] | bytes, repeat: int = 1) -> list[dict[str, Any]]:
        if isinstance(actions, bytes):
            act_bytes = actions
        else:
            act_bytes = bytes(int(a) & 7 for a in actions)
        if len(act_bytes) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(act_bytes)}")
        payload = bytes([max(1, min(255, int(repeat)))]) + act_bytes
        self._send(CMD_STEP, payload)
        return _unpack_states(self._recv_frame())

    def snapshot(self, agent_id: int) -> bytes:
        self._send(CMD_SNAPSHOT, struct.pack("<H", agent_id))
        return self._recv_frame()

    def restore(self, agent_id: int, blob: bytes) -> bool:
        self._send(CMD_RESTORE, struct.pack("<H", agent_id) + blob)
        assert self._conn is not None
        ack = _recv_exact(self._conn, 1)
        return ack == b"\x01"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._conn is not None:
            try:
                self._send(CMD_CLOSE, b"")
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
            self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __enter__(self) -> "GodotWorker":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
