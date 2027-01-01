#!/usr/bin/env python3
"""Receive framed H.264 stream from MingjuRokidProbe, measure latency/FPS, save raw .h264 & decoded sample."""
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def main():
    host = sys.argv[1]
    port = int(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    h264_path = out_dir / "stream.h264"

    sock = None
    for _ in range(40):
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            sock.settimeout(5.0)
            break
        except OSError:
            time.sleep(0.2)
    if sock is None:
        print("ERROR: could not connect to glasses stream server", file=sys.stderr)
        sys.exit(1)

    packets = []
    t0 = None
    with open(h264_path, "wb") as f:
        try:
            while True:
                hdr = recv_exact(sock, 32)
                magic, seq, pts_us, enc_done_ns, flags, length = struct.unpack(">IIQQII", hdr)
                if magic != 0x4D4A4652:
                    raise ValueError(f"bad magic {magic:#x}")
                payload = recv_exact(sock, length)
                t_recv = time.monotonic()
                if t0 is None:
                    t0 = t_recv
                f.write(payload)
                packets.append((seq, pts_us, enc_done_ns, flags, length, t_recv))
        except (EOFError, socket.timeout):
            pass
        finally:
            sock.close()

    if not packets:
        print("ERROR: received 0 packets", file=sys.stderr)
        sys.exit(1)

    # Filter out codec config packets (flag 2) for frame stats
    frames = [p for p in packets if (p[3] & 2) == 0]
    elapsed = frames[-1][5] - frames[0][5] if len(frames) > 1 else 0.0
    total_bytes = sum(p[4] for p in packets)
    fps = (len(frames) - 1) / elapsed if elapsed > 0 else 0.0
    kbps = (total_bytes * 8 / 1000.0) / elapsed if elapsed > 0 else 0.0

    # Compute inter-frame arrival gaps & relative jitter vs glasses encode_done_ns
    gaps_ms = [(frames[i][5] - frames[i - 1][5]) * 1000.0 for i in range(1, len(frames))]
    enc_gaps_ms = [(frames[i][2] - frames[i - 1][2]) / 1e6 for i in range(1, len(frames))]
    # Relative transit delay (normalized to min observed offset)
    rel_offsets_ms = [((p[5] - t0) * 1000.0) - ((p[2] - frames[0][2]) / 1e6) for p in frames]
    min_off = min(rel_offsets_ms)
    jitter_ms = [x - min_off for x in rel_offsets_ms]
    jitter_sorted = sorted(jitter_ms)
    p50_j = jitter_sorted[len(jitter_sorted) // 2]
    p95_j = jitter_sorted[min(len(jitter_sorted) - 1, int(len(jitter_sorted) * 0.95))]
    max_j = jitter_sorted[-1]

    # Measure glasses-side encode latency: encode_done_ns - pts_us*1000 (if same clock domain)
    # Note: MediaCodec Surface pts is typically CLOCK_MONOTONIC / elapsedRealtimeNanos
    enc_lat_ms = [(p[2] / 1e6) - (p[1] / 1000.0) for p in frames]
    enc_valid = [x for x in enc_lat_ms if 0 <= x < 2000]

    print(f"Packets={len(packets)} Frames={len(frames)} Bytes={total_bytes} Elapsed={elapsed:.2f}s")
    print(f"Measured FPS={fps:.2f} Bitrate={kbps:.0f} kbps")
    if gaps_ms:
        gs = sorted(gaps_ms)
        print(
            f"Arrival gap ms: p50={gs[len(gs)//2]:.1f} "
            f"p95={gs[min(len(gs)-1, int(len(gs)*0.95))]:.1f} max={gs[-1]:.1f}"
        )
    if enc_gaps_ms:
        es = sorted(enc_gaps_ms)
        print(
            f"Glasses encode interval ms: p50={es[len(es)//2]:.1f} "
            f"p95={es[min(len(es)-1, int(len(es)*0.95))]:.1f} max={es[-1]:.1f}"
        )
    print(f"Network transit jitter above min ms: p50={p50_j:.1f} p95={p95_j:.1f} max={max_j:.1f}")
    if enc_valid:
        ev = sorted(enc_valid)
        print(
            f"Capture->EncodeDone ms (same-clock): p50={ev[len(ev)//2]:.1f} "
            f"p95={ev[min(len(ev)-1, int(len(ev)*0.95))]:.1f} max={ev[-1]:.1f}"
        )

    # Probe H.264 & convert to MP4 + extract a sample frame
    mp4_path = out_dir / "stream.mp4"
    sample_jpg = out_dir / "stream_frame.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "h264", "-i", str(h264_path), "-c", "copy", str(mp4_path)],
        check=False,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "h264", "-i", str(h264_path),
            "-vf", "select=eq(n\\,15)", "-vframes", "1", str(sample_jpg),
        ],
        check=False,
    )
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate",
            "-of", "default=noprint_wrappers=1", str(h264_path),
        ],
        capture_output=True, text=True,
    )
    print("=== ffprobe ===")
    print(probe.stdout.strip())


if __name__ == "__main__":
    main()
