import os
import socket
import threading
from typing import Optional

import torch.distributed as dist

# Communication types used when talking to the scheduler.
COMM_TYPE_P2P = "p2p"
COMM_TYPE_MOE_DISPATCH = "moe_dispatch"
COMM_TYPE_MOE_COMBINE = "moe_combine"
_COMM_TYPES = {COMM_TYPE_P2P, COMM_TYPE_MOE_DISPATCH, COMM_TYPE_MOE_COMBINE}

# Defaults favor low latency. Override via environment if needed.
_DEFAULT_HOST = os.getenv("COMM_SCHEDULER_HOST", "127.0.0.1")
_DEFAULT_PORT = int(os.getenv("COMM_SCHEDULER_PORT", "9000"))
_DEFAULT_TIMEOUT_MS = float(os.getenv("COMM_SCHEDULER_TIMEOUT_MS", "1.0"))


class _SchedulerClient:
    """Lightweight persistent TCP client for the comm scheduler."""

    def __init__(self, host: str, port: int, timeout_ms: float) -> None:
        self.host = host
        self.port = port
        self.timeout_s = max(timeout_ms, 0.0) / 1000.0
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()

    def _close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _ensure_socket(self) -> None:
        if self._sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(self.timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.connect((self.host, self.port))
            self._sock = sock

    def _recv_line(self) -> bytes:
        assert self._sock is not None
        data = bytearray()
        while True:
            chunk = self._sock.recv(64)
            if not chunk:
                raise RuntimeError("scheduler closed the connection")
            data.extend(chunk)
            if b"\n" in chunk or len(data) >= 64:
                break
        return bytes(data).split(b"\n", 1)[0]

    def schedule(
        self,
        task_type: str,
        node_id: Optional[int] = None,
        event: str = "start",
        *,
        raise_on_error: bool = True,
    ) -> bool:
        if task_type not in _COMM_TYPES:
            if raise_on_error:
                raise ValueError(f"unsupported task_type {task_type}")
            return False
        if not dist.is_available() or not dist.is_initialized():
            if raise_on_error:
                raise RuntimeError("torch.distributed must be initialized before scheduling")
            return False
        rank = dist.get_rank() if node_id is None else int(node_id)
        payload = f'{{"node_id":{rank},"type":"{task_type}","event":"{event}"}}'.encode("ascii")

        with self._lock:
            try:
                self._ensure_socket()
                assert self._sock is not None
                self._sock.sendall(payload + b"\n")
                resp = self._recv_line()
            except Exception as exc:
                self._close()
                if raise_on_error:
                    raise RuntimeError(f"scheduler request failed for {task_type}") from exc
                return False

        if resp not in (b'{"allow":1}', b'{"allow":true}', b'1', b'{"a":1}'):
            if raise_on_error:
                raise RuntimeError(f"scheduler blocked {task_type}, response={resp!r}")
            return False
        return True


_CLIENTS: dict[str, _SchedulerClient] = {}
_CLIENTS_LOCK = threading.Lock()


def _get_client(task_type: str) -> _SchedulerClient:
    if task_type not in _COMM_TYPES:
        raise ValueError(f"unsupported task_type {task_type}")

    global _CLIENTS
    client = _CLIENTS.get(task_type)
    if client is None:
        with _CLIENTS_LOCK:
            client = _CLIENTS.get(task_type)
            if client is None:
                client = _SchedulerClient(
                    host=_DEFAULT_HOST, port=_DEFAULT_PORT, timeout_ms=_DEFAULT_TIMEOUT_MS
                )
                _CLIENTS[task_type] = client
    return client


def schedule_comm(task_type: str, node_id: Optional[int] = None) -> None:
    """Notify the scheduler before running a communication step."""
    client = _get_client(task_type)
    client.schedule(task_type, node_id=node_id, event="start", raise_on_error=True)


def notify_comm_complete(task_type: str, node_id: Optional[int] = None) -> None:
    """Best-effort notification after a communication step completes."""
    client = _get_client(task_type)
    # Swallow errors to avoid disrupting the training loop.
    client.schedule(task_type, node_id=node_id, event="done", raise_on_error=False)
