#!/usr/bin/env python3
"""Drive concurrent 4:3 H.264 stream + Chinese HUD display/clear latency test on Rokid Glasses 2."""
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path


def send_hud_cmd(sock: socket.socket, cmd: str) -> tuple[float, str]:
    t0 = time.monotonic()
    sock.sendall((cmd + "\n").encode("utf-8"))
    buf = bytearray()
    while not buf.endswith(b"\n"):
        chunk = sock.recv(1024)
        if not chunk:
            break
        buf.extend(chunk)
    rtt_ms = (time.monotonic() - t0) * 1000.0
    return rtt_ms, buf.decode("utf-8", errors="replace").strip()


def run_hud_sequence(host: str, hud_port: int, results: list):
    sock = None
    for _ in range(40):
        try:
            sock = socket.create_connection((host, hud_port), timeout=5.0)
            sock.settimeout(5.0)
            break
        except OSError:
            time.sleep(0.2)
    if sock is None:
        results.append(("ERROR", 0.0, "could not connect HUD"))
        return

    steps = [
        (1.0, "SHOW|打 四万|听 三条 六条 · 8张|1920x1440 10fps"),
        (4.0, "CLEAR"),
        (2.0, "SHOW|可碰 九筒|优先于吃牌|响应提醒"),
        (4.0, "CLEAR"),
        (2.0, "SHOW|可胡 七条|清一色 · 自摸|高优先"),
        (4.0, "CLEAR"),
        (1.0, "BATTERY"),
    ]
    try:
        for wait_s, cmd in steps:
            time.sleep(wait_s)
            rtt, resp = send_hud_cmd(sock, cmd)
            results.append((cmd.split("|")[0], rtt, resp))
            print(f"[HUD] {cmd.split('|')[0]:7s} RTT={rtt:6.1f} ms  resp={resp}", flush=True)
    finally:
        sock.close()


def main():
    host = sys.argv[1]
    stream_port = int(sys.argv[2])
    hud_port = int(sys.argv[3])
    out_dir = Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)

    hud_results = []
    hud_thread = threading.Thread(target=run_hud_sequence, args=(host, hud_port, hud_results), daemon=True)
    hud_thread.start()

    recv_script = Path(__file__).parent / "receive_stream.py"
    proc = subprocess.run(
        [sys.executable, str(recv_script), host, str(stream_port), str(out_dir)],
        capture_output=True, text=True,
    )
    hud_thread.join(timeout=5.0)

    print("=== STREAM BENCHMARK ===")
    print(proc.stdout.strip())
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip())


if __name__ == "__main__":
    main()
