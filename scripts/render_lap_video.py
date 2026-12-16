#!/usr/bin/env python3
"""
Renders a high-clarity MP4 video from a recorded ROS 2 bag (.db3) on Track 4,
showing the live car position, trajectory trail, planned PCHIP path, speed,
each completed lap time, and the fastest lap time.

Usage:
  python3 render_lap_video.py <bag_dir> <out_mp4> <title> <lap_times_comma_sep> [speedup]
"""

import csv
import math
import os
import sqlite3
import struct
import subprocess
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def load_bag_ips(bag_dir: str):
    db_files = [f for f in os.listdir(bag_dir) if f.endswith('.db3')]
    if not db_files:
        raise FileNotFoundError(f'No .db3 file in {bag_dir}')
    db_path = os.path.join(bag_dir, db_files[0])
    conn = sqlite3.connect(db_path)
    topics = {name: tid for tid, name in conn.execute('SELECT id, name FROM topics').fetchall()}
    ips_tid = topics['/autodrive/f1tenth_1/ips']
    rows = conn.execute(
        'SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp ASC',
        (ips_tid,)
    ).fetchall()
    conn.close()

    ts, xs, ys = [], [], []
    for t_ns, blob in rows:
        # CDR header (4 bytes) + geometry_msgs/Point (3 x float64)
        x, y, _ = struct.unpack('<ddd', blob[4:28])
        ts.append(t_ns * 1e-9)
        xs.append(x)
        ys.append(y)
    ts = np.array(ts) - ts[0]
    return ts, np.array(xs), np.array(ys)


def main():
    if len(sys.argv) < 5:
        print('Usage: render_lap_video.py <bag_dir> <out_mp4> <title> <lap_times_csv> [speedup]')
        sys.exit(1)

    bag_dir = sys.argv[1]
    out_mp4 = sys.argv[2]
    title = sys.argv[3]
    lap_times = [float(x) for x in sys.argv[4].split(',') if x.strip()]
    speedup = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, 'maps', 'Track4_Exact.yaml')) as f:
        meta = yaml.safe_load(f)
    img = np.flipud(np.array(Image.open(os.path.join(base, 'maps', meta['image'])).convert('L')))
    res = float(meta['resolution'])
    ox, oy = meta['origin'][0], meta['origin'][1]
    h, w = img.shape
    extent = [ox, ox + w * res, oy, oy + h * res]

    with open(os.path.join(base, 'waypoints', 'smoothed_path.csv')) as f:
        smooth = np.array([(float(r['x']), float(r['y'])) for r in csv.DictReader(f)])

    ts, xs, ys = load_bag_ips(bag_dir)
    total_dur = float(ts[-1])
    # Compute cumulative lap end times (offset by ~6s start-line crossing)
    start_offset = max(0.0, total_dur - sum(lap_times) - 1.5)
    lap_ends = np.cumsum(lap_times) + start_offset

    # Compute smoothed speed from IPS
    dt = np.maximum(np.diff(ts), 1e-3)
    spd = np.hypot(np.diff(xs), np.diff(ys)) / dt
    spd = np.concatenate(([0.0], spd))

    fps = 24
    video_dur = max(6.0, total_dur / speedup)
    n_frames = int(video_dur * fps)
    frame_times = np.linspace(0.0, total_dur, n_frames)

    fig, (ax, ax_hud) = plt.subplots(
        1, 2, figsize=(10.5, 6.4), dpi=120,
        gridspec_kw={'width_ratios': [1.45, 1.0]}
    )
    fig.patch.set_facecolor('#111827')

    ax.set_facecolor('#111827')
    ax.imshow(img, cmap='gray', origin='lower', extent=extent)
    ax.plot(smooth[:, 0], smooth[:, 1], color='#38bdf8', linewidth=1.8, alpha=0.85, label='PCHIP Path')
    ax.plot(smooth[0, 0], smooth[0, 1], 'o', color='#22c55e', markersize=8, label='Start / Finish')
    trail_line, = ax.plot([], [], color='#facc15', linewidth=1.6, alpha=0.85, label='Vehicle Trail')
    car_dot, = ax.plot([], [], 'o', color='#ef4444', markersize=9, markeredgecolor='white', markeredgewidth=1.2, label='F1TENTH Car')
    ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel('X (m)', color='#d1d5db')
    ax.set_ylabel('Y (m)', color='#d1d5db')
    ax.tick_params(colors='#9ca3af')
    ax.legend(loc='upper right', facecolor='#1f2937', edgecolor='#374151', labelcolor='white', fontsize=8)
    ax.grid(True, alpha=0.2)

    ax_hud.set_facecolor('#1f2937')
    ax_hud.axis('off')
    hud_text = ax_hud.text(
        0.06, 0.95, '', transform=ax_hud.transAxes,
        va='top', ha='left', color='white', fontsize=10.5, family='monospace'
    )
    fig.tight_layout()

    fig.canvas.draw()
    width_px, height_px = fig.canvas.get_width_height()

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{width_px}x{height_px}', '-pix_fmt', 'rgb24',
        '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22',
        out_mp4
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for t in frame_times:
        idx = int(np.searchsorted(ts, t, side='right')) - 1
        idx = max(0, min(idx, len(ts) - 1))

        # Interpolate smooth position
        cx, cy, cs = xs[idx], ys[idx], spd[idx]
        trail_line.set_data(xs[:idx + 1], ys[:idx + 1])
        car_dot.set_data([cx], [cy])

        completed = [lt for lt, te in zip(lap_times, lap_ends) if t >= te]
        cur_lap = min(len(completed) + 1, len(lap_times))
        lap_start = start_offset if len(completed) == 0 else lap_ends[len(completed) - 1]
        cur_lap_t = max(0.0, t - lap_start) if len(completed) < len(lap_times) else 0.0

        lines = [
            f'TRACK 4 — F1TENTH TELEMETRY',
            f'===========================',
            f'Sim Time : {t:6.1f} s ({speedup:.0f}x)',
            f'Position : ({cx:5.2f}, {cy:5.2f}) m',
            f'Speed    : {cs:5.2f} m/s',
            f'Lap      : {cur_lap} / {len(lap_times)}',
            f'Cur Lap  : {cur_lap_t:6.2f} s',
            f'',
            f'COMPLETED LAP TIMES:',
            f'---------------------------',
        ]
        for i, lt in enumerate(completed, 1):
            lines.append(f'  Lap {i:2d} : {lt:7.3f} s')
        if completed:
            best = min(completed)
            best_i = completed.index(best) + 1
            lines.append(f'---------------------------')
            lines.append(f'FASTEST LAP: {best:.3f} s (Lap {best_i})')
        else:
            lines.append('  (running Lap 1...)')

        hud_text.set_text('\n'.join(lines))
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())

    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    print(f'Rendered video -> {out_mp4} ({n_frames} frames, {video_dur:.1f}s)')


if __name__ == '__main__':
    main()
