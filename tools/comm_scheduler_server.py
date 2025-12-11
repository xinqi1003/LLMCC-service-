import argparse
import json
import socket
import threading


ACK = b'{"allow":1}\n'


class _Counters:
    def __init__(self) -> None:
        self.start_total = 0
        self.done_total = 0
        self.start = {"p2p": 0, "moe_dispatch": 0, "moe_combine": 0}
        self.done = {"p2p": 0, "moe_dispatch": 0, "moe_combine": 0}
        self._lock = threading.Lock()

    def record(self, node_id: int, comm_type: str, event: str) -> None:
        event = "start" if event not in ("start", "done") else event
        with self._lock:
            if event == "start":
                self.start_total += 1
                if comm_type in self.start:
                    self.start[comm_type] += 1
            else:
                self.done_total += 1
                if comm_type in self.done:
                    self.done[comm_type] += 1
            print(
                f"[scheduler] node={node_id} type={comm_type} event={event} "
                f"start_total={self.start_total} done_total={self.done_total} "
                f"starts(p2p={self.start['p2p']}, dispatch={self.start['moe_dispatch']}, combine={self.start['moe_combine']}) "
                f"dones(p2p={self.done['p2p']}, dispatch={self.done['moe_dispatch']}, combine={self.done['moe_combine']})",
                flush=True,
            )


def _handle_client(conn: socket.socket, counters: _Counters) -> None:
    buffer = b""
    try:
        while True:
            data = conn.recv(1024)
            if not data:
                break
            buffer += data
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if not line:
                    continue
                try:
                    payload = json.loads(line.decode("ascii"))
                except json.JSONDecodeError:
                    continue
                comm_type = payload.get("type") or payload.get("comm_type")
                event = payload.get("event", "start")
                node_id = payload.get("node_id")
                if comm_type is None or node_id is None:
                    continue
                counters.record(node_id, comm_type, event)
                conn.sendall(ACK)
    finally:
        conn.close()


def serve(host: str, port: int) -> None:
    counters = _Counters()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen()
        print(f"[scheduler] listening on {host}:{port}", flush=True)
        while True:
            conn, addr = server.accept()
            thread = threading.Thread(target=_handle_client, args=(conn, counters), daemon=True)
            thread.start()
            print(f"[scheduler] accepted connection from {addr}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal scheduler for comm gating.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[scheduler] shutting down", flush=True)
