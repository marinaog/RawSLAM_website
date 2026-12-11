"""
Render smooth fly-through videos of trained RawSLAM models for the project page.

For one scene it loads a trained LDR model and a trained HDR model, interpolates a
smooth camera path through the HDR run's estimated keyframe poses, renders both models
along exactly that path, and encodes:

  <out>/<scene>/stack.mp4    one video, two streams stacked vertically (perfect sync)
  <out>/<scene>/stack.webm   same content as VP9, for browsers without H.264:
                             top    = 8-bit render of the LDR (8-bit input) model
                             bottom = HDR (16-bit linear input) model, log2-encoded so the
                                      page can apply exposure / tone mapping in a shader:
                                      v = (log2(max(x, 2^-STOPS)) + STOPS) / STOPS
  <out>/<scene>/poster.jpg   first frame of the LDR stream for the <video> poster
  <out>/<scene>/meta.json    white level, encoding range, fps, frame count

Both runs start from the ground-truth first pose, so their maps share a world frame
(for the shipped short segments the two estimated trajectories agree to ~1 cm).

Run from the repository root with the MonoGS environment, e.g.:

  python website/tools/render_flythrough.py --scene christmas \
      --hdr_run results/datasets_rawslam/christmas/short_901_1006christmas_raw_l1reinhard_logexp_max_grad_weight_ssimTrue \
      --ldr_run results/datasets_rawslam/christmas/short_901_1006christmas_srgb_l1reinhard_logexp_max_grad_weight \
      --ffmpeg /path/to/ffmpeg
"""

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import torch
from munch import munchify
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from gaussian_splatting.gaussian_renderer import render  # noqa: E402
from gaussian_splatting.scene.gaussian_model import GaussianModel  # noqa: E402
from gaussian_splatting.utils.graphics_utils import focal2fov  # noqa: E402
from utils.camera_utils import Camera  # noqa: E402
from utils.config_utils import load_config  # noqa: E402

LOG_STOPS = 12.0  # dynamic range kept in the log-encoded HDR video (2^-12 .. 1)


def load_model(run_dir):
    config = load_config(os.path.join(run_dir, "config.yml"))
    is_raw = bool(config["Dataset"].get("raw", False))
    use_logexp = bool(config.get("pipeline_params", {}).get("use_logexp", False))
    gaussians = GaussianModel(
        sh_degree=config["model_params"]["sh_degree"],
        config=config,
        raw=is_raw,
        use_mlp=False,
        use_logexp=use_logexp,
    )
    gaussians.load_ply(os.path.join(run_dir, "point_cloud/final/point_cloud.ply"))
    return config, gaussians, is_raw


def smooth_path(run_dir, slow, sigma):
    """Dense, smoothed camera-to-world poses through the run's estimated keyframes."""
    with open(os.path.join(run_dir, "plot/trj_final.json")) as f:
        traj = json.load(f)
    ids = np.array(traj["trj_id"], dtype=np.float64)
    c2w = np.array(traj["trj_est"], dtype=np.float64)
    order = np.argsort(ids)
    ids, c2w = ids[order], c2w[order]

    t = np.arange(ids[0], ids[-1] + 1e-9, 1.0 / slow)
    rots = Slerp(ids, Rotation.from_matrix(c2w[:, :3, :3]))(t)
    trans = np.stack([np.interp(t, ids, c2w[:, i, 3]) for i in range(3)], axis=1)

    # Gaussian smoothing removes the kinks of piecewise interpolation between keyframes.
    trans = gaussian_filter1d(trans, sigma, axis=0, mode="nearest")
    q = rots.as_quat()
    for i in range(1, len(q)):  # keep quaternion hemisphere consistent before filtering
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    q /= np.linalg.norm(q, axis=1, keepdims=True)

    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(q).as_matrix()
    poses[:, :3, 3] = trans
    return poses


def make_camera(c2w, calib, uid):
    W, H = int(calib["width"]), int(calib["height"])
    fx, fy, cx, cy = calib["fx"], calib["fy"], calib["cx"], calib["cy"]
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda:0")
    cam = Camera.init_from_gui(
        uid, w2c, focal2fov(fx, W), focal2fov(fy, H), fx, fy, cx, cy, H, W
    )
    cam.update_RT(cam.R_gt, cam.T_gt)
    return cam


@torch.no_grad()
def render_linear(gaussians, config, is_raw, cam):
    pipe = munchify(config["pipeline_params"])
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda:0")
    alpha = 1.0 / 65535.0 if is_raw else 1.0 / 255.0
    out = render(cam, gaussians, pipe, bg, alpha_threshold=alpha)["render"]
    return torch.clamp(out, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()  # HxWx3 RGB


def open_encoder(ffmpeg, path, w, h, fps, crf, codec="h264"):
    """H.264 MP4 (universal) or VP9 WebM (for browsers built without H.264, e.g. some Linux Chromium)."""
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    ]
    if codec == "h264":
        cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-movflags", "+faststart", path]
    else:
        cmd += ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf + 10), "-row-mt", "1",
                "-deadline", "good", "-cpu-used", "2", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--hdr_run", required=True)
    ap.add_argument("--ldr_run", required=True)
    ap.add_argument("--out", default="website/static/videos")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--slow", type=float, default=2.5, help="slow-motion factor vs. 30 fps capture")
    ap.add_argument("--sigma", type=float, default=6.0, help="path smoothing (in output frames)")
    ap.add_argument("--crf", type=int, default=24)
    ap.add_argument("--no_boomerang", action="store_true", help="do not append the reversed path")
    ap.add_argument("--no_webm", action="store_true", help="skip the VP9 WebM fallback")
    args = ap.parse_args()

    out_dir = os.path.join(args.out, args.scene)
    os.makedirs(out_dir, exist_ok=True)

    hdr_cfg, hdr_model, hdr_is_raw = load_model(args.hdr_run)
    ldr_cfg, ldr_model, ldr_is_raw = load_model(args.ldr_run)
    assert hdr_is_raw and not ldr_is_raw, "expected --hdr_run to be raw and --ldr_run to be sRGB"
    calib = hdr_cfg["Dataset"]["Calibration"]

    poses = smooth_path(args.hdr_run, args.slow, args.sigma)
    if not args.no_boomerang:
        poses = np.concatenate([poses, poses[-2:0:-1]], axis=0)  # seamless loop
    print(f"[{args.scene}] rendering {len(poses)} frames")

    size = (args.width, args.height)
    encoders = [open_encoder(args.ffmpeg, os.path.join(out_dir, "stack.mp4"),
                             args.width, 2 * args.height, args.fps, args.crf, "h264")]
    if not args.no_webm:
        encoders.append(open_encoder(args.ffmpeg, os.path.join(out_dir, "stack.webm"),
                                     args.width, 2 * args.height, args.fps, args.crf, "vp9"))

    p97 = []
    for i, c2w in enumerate(poses):
        cam = make_camera(c2w, calib, i)
        hdr = cv2.resize(render_linear(hdr_model, hdr_cfg, True, cam), size, interpolation=cv2.INTER_AREA)
        ldr = cv2.resize(render_linear(ldr_model, ldr_cfg, False, cam), size, interpolation=cv2.INTER_AREA)
        p97.append(float(np.percentile(hdr, 97)))
        ldr8 = (np.clip(ldr, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        if i == 0:
            cv2.imwrite(os.path.join(out_dir, "poster.jpg"), cv2.cvtColor(ldr8, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

        log = (np.log2(np.maximum(hdr, 2.0 ** -LOG_STOPS)) + LOG_STOPS) / LOG_STOPS
        hdr8 = (np.clip(log, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        frame = np.vstack([ldr8, hdr8]).tobytes()
        for enc in encoders:
            enc.stdin.write(frame)
        if i % 100 == 0:
            print(f"  frame {i}/{len(poses)}")

    for enc in encoders:
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("ffmpeg failed")

    # One white level per sequence (median of per-frame 97th percentiles), as a
    # flicker-free version of the RawNeRF-style percentile tone mapping used in the paper.
    white = float(np.median(p97))

    meta = {
        "scene": args.scene,
        "white_level": white,
        "log_stops": LOG_STOPS,
        "fps": args.fps,
        "frames": int(len(poses)),
        "width": args.width,
        "height": args.height,
        "hdr_run": os.path.basename(os.path.normpath(args.hdr_run)),
        "ldr_run": os.path.basename(os.path.normpath(args.ldr_run)),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
