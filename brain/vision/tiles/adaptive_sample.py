"""Causal pixel-and-timestamp adaptive frame sampler (5 <-> 15 fps).

Uses only current and past decoded pixels and presentation timestamps.
Never accesses ground truth, future frames, or evaluation modules.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    from predict import frames as video_frames
except ImportError:
    from brain.vision.tiles.predict import frames as video_frames


@dataclass(frozen=True)
class AdaptiveConfig:
    """Fixed physical parameters for causal hand-zone adaptive sampling."""

    thumb_width: int = 160
    upper_top: float = 0.05
    hand_top: float = 0.55
    grid_rows: int = 3
    grid_cols: int = 6
    diff_thresh: int = 20
    min_motion_dt_ms: float = 25.0
    occ_horizon_ms: float = 100.0
    buffer_ms: float = 260.0
    turn_speed_fw_s: float = 0.14
    turn_upper_frac: float = 0.12
    turn_hold_ms: float = 100.0
    occ_max_shift_fw: float = 0.03
    local_motion_thresh: float = 0.22
    occlusion_thresh: float = 0.32
    burst_hold_ms: float = 650.0
    burst_extend_ms: float = 250.0
    max_burst_ms: float = 950.0
    cooldown_ms: float = 400.0
    gap_ms: float = 700.0
    dup_eps_ms: float = 1e-6
    grid_eps_ms: float = 0.01
    vfr_reanchor_ms: float = 5.0


@dataclass(frozen=True)
class SampleDecision:
    """Causal per-frame sampling decision and lightweight telemetry."""

    emit: bool
    index: int | None
    t_ms: float
    segment: int
    active_fps: int
    in_burst: bool
    duplicate: bool
    discontinuity: str | None
    head_turn: bool
    global_speed: float
    upper_change: float
    local_motion: float
    occlusion_change: float


def _validate_rates(base_fps: int, high_fps: int) -> None:
    if not (1 <= base_fps <= 60 and 1 <= high_fps <= 60 and base_fps <= high_fps):
        raise ValueError("采样率须满足 1 <= base_fps <= high_fps <= 60")


def _to_thumbnail(image: np.ndarray, width: int) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
        raise ValueError("输入帧图像无效")
    h, w = image.shape[:2]
    if h < 2 or w < 2:
        raise ValueError("输入帧尺寸过小")
    th = max(16, round(width * h / w))
    small = cv2.resize(image, (width, th), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if small.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        small = cv2.cvtColor(small, code)
    elif small.dtype != np.uint8:
        small = np.clip(small, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(small, (3, 3), 0)


def _grid_peak(region: np.ndarray, rows: int, cols: int, thresh: int) -> float:
    h, w = region.shape[:2]
    if h < rows or w < cols:
        return float((region > thresh).mean()) if region.size else 0.0
    best = 0.0
    for r in range(rows):
        y0 = r * h // rows
        y1 = (r + 1) * h // rows
        for c in range(cols):
            x0 = c * w // cols
            x1 = (c + 1) * w // cols
            val = float((region[y0:y1, x0:x1] > thresh).mean())
            if val > best:
                best = val
    return best


class AdaptiveSampler:
    """Strictly causal pixel+timestamp sampler supporting 5<->15 fps adaptation."""

    def __init__(
        self,
        base_fps: int = 5,
        high_fps: int = 15,
        config: AdaptiveConfig | None = None,
        gap_ms: float | None = None,
        record_trace: bool = False,
    ) -> None:
        _validate_rates(base_fps, high_fps)
        cfg = config or AdaptiveConfig()
        if gap_ms is not None:
            cfg = AdaptiveConfig(**{**asdict(cfg), "gap_ms": float(gap_ms)})
        if cfg.gap_ms <= 0:
            raise ValueError("断流阈值 gap_ms 必须为正数")
        self.config = cfg
        self.base_fps = int(base_fps)
        self.high_fps = int(high_fps)
        self.record_trace = bool(record_trace)
        self.reset()

    def reset(self) -> None:
        self.segment = 1
        self.emitted_count = 0
        self.episodes: list[dict] = []
        self.trace: list[dict] = []
        self.stats: dict[str, float | int] = {
            "raw_frames": 0,
            "valid_frames": 0,
            "emitted_frames": 0,
            "burst_raw_frames": 0,
            "burst_emitted_frames": 0,
            "head_turn_frames": 0,
            "duplicates_skipped": 0,
            "gaps": 0,
            "seeks": 0,
            "burst_time_ms": 0.0,
            "total_time_ms": 0.0,
            "motion_sec": 0.0,
        }
        self._prev_raw_ms: float | None = None
        self._last_emit_ms: float | None = None
        self._next_due: dict[int, float] = {}
        self._active_fps: int = self.base_fps
        self._in_burst: bool = False
        self._burst_until_ms: float = -math.inf
        self._burst_max_end_ms: float = -math.inf
        self._cooldown_until_ms: float = -math.inf
        self._turn_until_ms: float = -math.inf
        self._open_episode: dict | None = None
        self._buf: deque[tuple[float, np.ndarray, bool]] = deque()
        self._hann: np.ndarray | None = None
        self._last_shape: tuple[int, int] | None = None
        self._finished: bool = False

    def set_rates(self, base_fps: int, high_fps: int) -> None:
        """Switch sampling rates live without clearing segment or motion continuity."""
        _validate_rates(base_fps, high_fps)
        self.base_fps = int(base_fps)
        self.high_fps = int(high_fps)
        if self.base_fps == self.high_fps and self._in_burst:
            end_ms = self._prev_raw_ms if self._prev_raw_ms is not None else 0.0
            self._close_burst(end_ms, "rate_change")
        new_active = self.high_fps if self._in_burst else self.base_fps
        if self._last_emit_ms is not None:
            for rate in (self.base_fps, self.high_fps):
                self._next_due.setdefault(rate, self._last_emit_ms + 1000.0 / rate)
        self._active_fps = new_active

    def _clear_visual_state(self) -> None:
        self._buf.clear()
        self._hann = None
        self._turn_until_ms = -math.inf
        self._cooldown_until_ms = -math.inf
        self._in_burst = False
        self._burst_until_ms = -math.inf
        self._burst_max_end_ms = -math.inf
        self._open_episode = None
        self._active_fps = self.base_fps

    def _close_burst(self, end_ms: float, reason: str) -> None:
        if not self._in_burst:
            return
        self._in_burst = False
        self._active_fps = self.base_fps
        if self._open_episode is not None:
            ep = self._open_episode
            ep["end_ms"] = round(float(end_ms), 3)
            ep["duration_ms"] = round(max(0.0, float(end_ms) - ep["start_ms"]), 3)
            ep["end_reason"] = reason
            self.episodes.append(ep)
            self._open_episode = None

    def _analyze_motion(
        self, t_ms: float, image: np.ndarray
    ) -> tuple[bool, float, float, float, float]:
        cfg = self.config
        t0 = time.perf_counter()
        gray = _to_thumbnail(image, cfg.thumb_width)
        th, tw = gray.shape[:2]
        if self._last_shape is not None and self._last_shape != (th, tw):
            self._buf.clear()
            self._hann = None
            self._turn_until_ms = -math.inf
        self._last_shape = (th, tw)

        y_top = max(1, int(th * cfg.upper_top))
        y_mid = max(y_top + 4, int(th * cfg.hand_top))
        upper_h = y_mid - y_top
        if self._hann is None or self._hann.shape != (upper_h, tw):
            self._hann = cv2.createHanningWindow((tw, upper_h), cv2.CV_32F)

        ref = None
        for r_ms, r_g, _ in reversed(self._buf):
            if t_ms - r_ms >= cfg.min_motion_dt_ms:
                ref = (r_ms, r_g)
                break

        occ_ref = None
        for r_ms, r_g, r_turn in reversed(self._buf):
            if r_turn:
                break
            dt_occ = t_ms - r_ms
            if dt_occ >= cfg.occ_horizon_ms:
                if dt_occ <= cfg.buffer_ms:
                    occ_ref = (r_ms, r_g)
                break

        is_turn = False
        g_speed = 0.0
        u_raw = 0.0
        local_ex = 0.0
        occ_ex = 0.0

        if ref is not None:
            r_ms, r_g = ref
            dt_s = max(1e-3, (t_ms - r_ms) / 1000.0)
            (dx, dy), _ = cv2.phaseCorrelate(
                np.float32(r_g[y_top:y_mid]),
                np.float32(gray[y_top:y_mid]),
                self._hann,
            )
            g_speed = float(math.hypot(dx, dy) / (tw * dt_s))
            raw_diff = cv2.absdiff(gray, r_g)
            u_raw = float((raw_diff[y_top:y_mid] > cfg.diff_thresh).mean())
            is_turn = g_speed >= cfg.turn_speed_fw_s or u_raw >= cfg.turn_upper_frac
            if is_turn:
                self._turn_until_ms = t_ms + cfg.turn_hold_ms
            elif t_ms >= self._turn_until_ms:
                M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                warped = cv2.warpAffine(
                    r_g, M, (tw, th), borderMode=cv2.BORDER_REPLICATE
                )
                resid = cv2.absdiff(gray, warped)
                mx = min(tw // 6, int(math.ceil(abs(dx))) + 2)
                my = min(th // 6, int(math.ceil(abs(dy))) + 2)
                u_slice = resid[max(y_top, my) : y_mid, mx : tw - mx]
                u_res = (
                    float((u_slice > cfg.diff_thresh).mean()) if u_slice.size else 0.0
                )
                l_slice = resid[y_mid : th - my, mx : tw - mx]
                l_peak = _grid_peak(
                    l_slice, cfg.grid_rows, cfg.grid_cols, cfg.diff_thresh
                )
                local_ex = max(0.0, l_peak - u_res)

                if occ_ref is not None:
                    _, o_g = occ_ref
                    (odx, ody), _ = cv2.phaseCorrelate(
                        np.float32(o_g[y_top:y_mid]),
                        np.float32(gray[y_top:y_mid]),
                        self._hann,
                    )
                    if math.hypot(odx, ody) / tw < cfg.occ_max_shift_fw:
                        Mo = np.float32([[1.0, 0.0, odx], [0.0, 1.0, ody]])
                        ow = cv2.warpAffine(
                            o_g, Mo, (tw, th), borderMode=cv2.BORDER_REPLICATE
                        )
                        ores = cv2.absdiff(gray, ow)
                        omx = min(tw // 6, int(math.ceil(abs(odx))) + 2)
                        omy = min(th // 6, int(math.ceil(abs(ody))) + 2)
                        ou_slice = ores[max(y_top, omy) : y_mid, omx : tw - omx]
                        ou_res = (
                            float((ou_slice > cfg.diff_thresh).mean())
                            if ou_slice.size
                            else 0.0
                        )
                        ol_slice = ores[y_mid : th - omy, omx : tw - omx]
                        ol_peak = _grid_peak(
                            ol_slice, cfg.grid_rows, cfg.grid_cols, cfg.diff_thresh
                        )
                        occ_ex = max(0.0, ol_peak - ou_res)

        self._buf.append((t_ms, gray, is_turn))
        while self._buf and t_ms - self._buf[0][0] > cfg.buffer_ms:
            self._buf.popleft()

        self.stats["motion_sec"] += time.perf_counter() - t0
        return is_turn, g_speed, u_raw, local_ex, occ_ex

    def step(self, t_ms: float, image: np.ndarray) -> SampleDecision:
        """Process one incoming frame causally and decide whether to emit it."""
        if not isinstance(t_ms, (int, float)) or not math.isfinite(t_ms):
            raise ValueError(f"时间戳无效: {t_ms!r}")
        if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
            raise ValueError("输入帧图像无效")

        ms = float(t_ms)
        cfg = self.config
        self.stats["raw_frames"] += 1
        self._finished = False

        # 1. Duplicate timestamp check (never double-count identical timestamp).
        if (
            self._prev_raw_ms is not None
            and abs(ms - self._prev_raw_ms) <= cfg.dup_eps_ms
        ):
            self.stats["duplicates_skipped"] += 1
            dec = SampleDecision(
                emit=False,
                index=None,
                t_ms=ms,
                segment=self.segment,
                active_fps=self._active_fps,
                in_burst=self._in_burst,
                duplicate=True,
                discontinuity=None,
                head_turn=False,
                global_speed=0.0,
                upper_change=0.0,
                local_motion=0.0,
                occlusion_change=0.0,
            )
            if self.record_trace:
                self.trace.append(asdict(dec))
            return dec

        # 2. Discontinuity check: backward seek (拖动) or stream gap (断流).
        discontinuity = None
        dt_ms = 0.0
        if self._prev_raw_ms is not None:
            if ms < self._prev_raw_ms - cfg.dup_eps_ms:
                discontinuity = "seek"
                self.stats["seeks"] += 1
                self._close_burst(self._prev_raw_ms, "seek")
                self._clear_visual_state()
                self._last_emit_ms = None
                self._next_due.clear()
                self.segment += 1
            elif ms - self._prev_raw_ms > cfg.gap_ms:
                discontinuity = "gap"
                self.stats["gaps"] += 1
                self._close_burst(self._prev_raw_ms, "gap")
                self._clear_visual_state()
                self._last_emit_ms = None
                self._next_due.clear()
                self.segment += 1
            else:
                dt_ms = ms - self._prev_raw_ms
                self.stats["total_time_ms"] += dt_ms
                if self._in_burst:
                    self.stats["burst_time_ms"] += dt_ms

        self.stats["valid_frames"] += 1
        self._prev_raw_ms = ms

        # 3. Lightweight causal motion & occlusion detection (skipped when fixed-rate).
        is_turn = False
        g_speed = 0.0
        u_raw = 0.0
        local_ex = 0.0
        occ_ex = 0.0

        if self.base_fps < self.high_fps:
            is_turn, g_speed, u_raw, local_ex, occ_ex = self._analyze_motion(ms, image)
            if is_turn:
                self.stats["head_turn_frames"] += 1
            motion_hit = local_ex >= cfg.local_motion_thresh
            occ_hit = occ_ex >= cfg.occlusion_thresh
            signal = motion_hit or occ_hit

            if self._in_burst:
                if self._open_episode is not None:
                    self._open_episode["peak_motion"] = round(
                        max(self._open_episode["peak_motion"], local_ex), 4
                    )
                    self._open_episode["peak_occlusion"] = round(
                        max(self._open_episode["peak_occlusion"], occ_ex), 4
                    )
                if is_turn:
                    self._close_burst(ms, "head_turn")
                    self._cooldown_until_ms = ms + cfg.cooldown_ms
                elif ms > self._burst_until_ms:
                    self._close_burst(ms, "expired")
                    self._cooldown_until_ms = ms + cfg.cooldown_ms
                elif signal:
                    self._burst_until_ms = min(
                        self._burst_max_end_ms,
                        max(self._burst_until_ms, ms + cfg.burst_extend_ms),
                    )
            else:
                if (
                    signal
                    and not is_turn
                    and ms >= self._turn_until_ms
                    and ms >= self._cooldown_until_ms
                ):
                    self._in_burst = True
                    self._burst_until_ms = ms + cfg.burst_hold_ms
                    self._burst_max_end_ms = ms + cfg.max_burst_ms
                    reason = (
                        "both"
                        if (motion_hit and occ_hit)
                        else ("hand_motion" if motion_hit else "occlusion_change")
                    )
                    self._open_episode = {
                        "segment": self.segment,
                        "start_ms": round(ms, 3),
                        "first_emitted_ms": None,
                        "trigger_latency_ms": None,
                        "end_ms": None,
                        "duration_ms": None,
                        "trigger_reason": reason,
                        "end_reason": None,
                        "emitted_frames": 0,
                        "peak_motion": round(local_ex, 4),
                        "peak_occlusion": round(occ_ex, 4),
                    }

        active_fps = self.high_fps if self._in_burst else self.base_fps
        self._active_fps = active_fps
        if self._in_burst:
            self.stats["burst_raw_frames"] += 1

        # Advance both clocks on every decoded frame. A burst can add
        # observations but never displace the original low-rate sample.
        def tick(rate):
            due = self._next_due.get(rate, ms)
            if ms + cfg.grid_eps_ms < due:
                return False
            if ms - due > cfg.vfr_reanchor_ms:
                due = ms
            self._next_due[rate] = due + 1000.0 / rate
            return True

        emit = tick(self.base_fps)
        if self.high_fps > self.base_fps:
            fast = tick(self.high_fps)
            if self._in_burst and fast and not emit:
                separation = 1000.0 / self.high_fps - cfg.grid_eps_ms
                emit = (
                    self._last_emit_ms is not None
                    and ms - self._last_emit_ms >= separation
                    and self._next_due[self.base_fps] - ms >= separation
                )

        out_index = None
        if emit:
            out_index = self.emitted_count
            self.emitted_count += 1
            self._last_emit_ms = ms
            self.stats["emitted_frames"] += 1
            if self._in_burst:
                self.stats["burst_emitted_frames"] += 1
                if self._open_episode is not None:
                    self._open_episode["emitted_frames"] += 1
                    if self._open_episode["first_emitted_ms"] is None:
                        self._open_episode["first_emitted_ms"] = round(ms, 3)
                        self._open_episode["trigger_latency_ms"] = round(
                            ms - self._open_episode["start_ms"], 3
                        )

        dec = SampleDecision(
            emit=emit,
            index=out_index,
            t_ms=ms,
            segment=self.segment,
            active_fps=active_fps,
            in_burst=self._in_burst,
            duplicate=False,
            discontinuity=discontinuity,
            head_turn=is_turn,
            global_speed=round(g_speed, 4),
            upper_change=round(u_raw, 4),
            local_motion=round(local_ex, 4),
            occlusion_change=round(occ_ex, 4),
        )
        if self.record_trace:
            self.trace.append(asdict(dec))
        return dec

    def finish(self) -> None:
        """Close any open burst episode at end-of-stream without duplicating frames."""
        if self._finished:
            return
        self._finished = True
        if self._in_burst and self._prev_raw_ms is not None:
            self._close_burst(self._prev_raw_ms, "eof")

    def summary(self) -> dict:
        self.finish()
        valid = int(self.stats["valid_frames"])
        total_ms = float(self.stats["total_time_ms"])
        burst_ms = float(self.stats["burst_time_ms"])
        return {
            "base_fps": self.base_fps,
            "high_fps": self.high_fps,
            "raw_frames": int(self.stats["raw_frames"]),
            "valid_frames": valid,
            "emitted_frames": int(self.stats["emitted_frames"]),
            "burst_raw_frames": int(self.stats["burst_raw_frames"]),
            "burst_emitted_frames": int(self.stats["burst_emitted_frames"]),
            "trigger_frame_ratio": round(self.stats["burst_raw_frames"] / valid, 4)
            if valid
            else 0.0,
            "trigger_time_ratio": round(burst_ms / total_ms, 4)
            if total_ms > 0
            else 0.0,
            "head_turn_frames": int(self.stats["head_turn_frames"]),
            "duplicates_skipped": int(self.stats["duplicates_skipped"]),
            "gaps": int(self.stats["gaps"]),
            "seeks": int(self.stats["seeks"]),
            "segments": self.segment,
            "motion_ms": round(float(self.stats["motion_sec"]) * 1000.0, 2),
            "episodes": list(self.episodes),
        }


def sample_stream(
    stream,
    base_fps: int = 5,
    high_fps: int = 15,
    config: AdaptiveConfig | None = None,
    sampler: AdaptiveSampler | None = None,
):
    """Yield (i, t_ms, img) causally from any (raw_i, t_ms, img) stream."""
    engine = sampler or AdaptiveSampler(
        base_fps=base_fps, high_fps=high_fps, config=config
    )
    try:
        for _, ms, image in stream:
            decision = engine.step(ms, image)
            if decision.emit:
                yield decision.index, ms, image
    finally:
        engine.finish()


def sample(
    path: Path | str,
    base_fps: int = 5,
    high_fps: int = 15,
    config: AdaptiveConfig | None = None,
    sampler: AdaptiveSampler | None = None,
):
    """v19.sample-compatible (i, t_ms, img) generator over a local video or image."""
    yield from sample_stream(
        video_frames(Path(path), 1, 0),
        base_fps=base_fps,
        high_fps=high_fps,
        config=config,
        sampler=sampler,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--base-fps", type=int, default=5)
    parser.add_argument("--high-fps", type=int, default=15)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    eng = AdaptiveSampler(
        base_fps=args.base_fps, high_fps=args.high_fps, record_trace=True
    )
    t0 = time.perf_counter()
    emitted = [(i, t) for i, t, _ in sample(args.input, sampler=eng)]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "input": str(args.input),
        "elapsed_ms": elapsed_ms,
        "summary": eng.summary(),
        "emitted": [{"index": i, "t_ms": t} for i, t in emitted],
        "timeline": eng.trace,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        sys.stdout.write(text)
