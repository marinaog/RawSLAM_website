"""
Render the 10x4 qualitative grid of the project page: one short looping clip per scene with
four synchronised panels side by side,

    MonoGS (LDR) | Ours (LDR) | Ours (HDR) | GT

Each clip covers 90 consecutive frames (3 s at 30 fps) centred on the frame shown in the
paper's qualitative figures (except CLIP_CENTER scenes), played forwards and then backwards (seamless loop). Runs and
frames are the ones used for RawSLAM/figures/<scene>/ (made by render_post_train.py), and
the rendering follows that script exactly:

  * long-run models at their training resolution (320x180, the configs' Dataset.Resize),
  * each model rendered at its OWN estimated camera poses: the keyframe poses saved in
    plot/trj_final.json, interpolated (Slerp + linear) for the few frames in between,
  * LDR renders / GT stored as 8-bit, as in the figure,
  * HDR renders shown with the plain sRGB curve and NO extra gain (clip to [0, 1]). The camera's
    8-bit sRGB stream (GT) is, up to ~0.2 stops, exactly that encoding of the same linear data
    (median GT/HDR exposure ratio 0.93-1.20 on all scenes, logged as gt_over_hdr_exposure), so all
    four panels share one brightness scale.
    The paper figures instead stretch every HDR image so its 99th percentile maps to 0.98
    (raw2normal); for scenes without highlights that brightens the panel a lot (kitchen x3.4 at
    the figure frame, x6.7 over the clip; coffee/boxes/nerdy_robot/small_city x1.3-1.6), which is
    why that is no longer used here. The figure check below still uses the paper's tone mapping.
  * clip window: 90 frames centred on the paper frame, unless CLIP_CENTER overrides it.

Outputs in <out>/<scene>/: clip.mp4 (H.264), clip.webm (VP9), poster.jpg, and
<out>/qualitative.json (runs, frames, scales). Run from the repository root with the MonoGS env:

  python website/tools/render_qualitative.py --ffmpeg /path/to/ffmpeg [--scenes coffee kitchen]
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
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from gaussian_splatting.gaussian_renderer import render  # noqa: E402
from gaussian_splatting.scene.gaussian_model import GaussianModel  # noqa: E402
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2  # noqa: E402
from utils.camera_utils import Camera  # noqa: E402
from utils.config_utils import load_config  # noqa: E402
from utils.dataset import load_dataset  # noqa: E402

R = "results/datasets_rawslam"

# scene: (paper frame, MonoGS run, Ours (LDR) run, Ours (HDR) run)
# Frames/runs identified by matching RawSLAM/figures/<scene>/*.png against comparison_results/.
# bottles uses figures/bottles2 (main paper); coat_rack is not in the paper (figure prepared, unused).
SCENES = {
    "bottles": (1686, "bottles_srgb_l1", "bottles_srgb_l1reinhard_logexp_max_grad_weight_4",
                "bottles_raw_l1reinhard_logexp_max_grad_weight_ssimTrue"),
    "boxes": (509, "boxes_srgb_l1", "boxes_srgb_l1reinhard_logexp_max_grad_weight",
              "boxes_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2"),
    "cabin": (1650, "cabin_srgb_l1_2", "cabin_srgb_l1reinhard_logexp_max_grad_weight_2",
              "cabin_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_3"),
    "candles": (2076, "candles_srgb_l1_2", "candles_srgb_l1reinhard_logexp_max_grad_weight_2",
                "candles_raw_l1reinhard_logexp_max_grad_weight_ssimTrue"),
    "christmas": (1081, "christmas_srgb_l1", "christmas_srgb_l1reinhard_logexp_max_grad_weight_3",
                  "christmas_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2"),
    "coat_rack": (1145, "coat_rack_srgb_l1", "coat_rack_srgb_l1reinhard_logexp_max_grad_weight_3",
                  "coat_rack_raw_l1reinhard_logexp_max_grad_weight_ssimTrue"),
    "coffee": (1551, "coffee_srgb_l1_4", "coffee_srgb_l1reinhard_logexp_max_grad_weight",
               "coffee_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2"),
    "kitchen": (1788, "kitchen_srgb_l1_2", "kitchen_srgb_l1reinhard_logexp_max_grad_weight",
                "kitchen_raw_l1reinhard_logexp_max_grad_weight_ssimTrue"),
    "nerdy_robot": (1635, "nerdy_robot_srgb_l1_nod1", "nerdy_robot_srgb_l1reinhard_logexp_max_grad_weight_3",
                    "nerdy_robot_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_3"),
    "small_city": (1337, "small_city_srgb_l1_3", "small_city_srgb_l1reinhard_logexp_max_grad_weight_2",
                   "small_city_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2"),
}

# Scenes whose clip is centred elsewhere than the paper frame (user choice, 2026-12-11).
CLIP_CENTER = {"candles": 1240}  # paper frame 2076 is at the very end, where MonoGS is a blur


def srgb_curve(x):
    return np.where(x <= 0.04045 / 12.92, x * 12.92, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


class Run:
    def __init__(self, scene, name):
        self.path = os.path.join(R, scene, name)
        self.config = load_config(os.path.join(self.path, "config.yml"))
        self.is_raw = bool(self.config["Dataset"].get("raw", False))
        pp = self.config.get("pipeline_params", {})
        self.gaussians = GaussianModel(sh_degree=self.config["model_params"]["sh_degree"], config=self.config,
                                       raw=self.is_raw, use_mlp=False, use_logexp=bool(pp.get("use_logexp", False)))
        self.gaussians.load_ply(os.path.join(self.path, "point_cloud/final/point_cloud.ply"))
        mp = munchify(self.config["model_params"])
        self.dataset = load_dataset(mp, mp.source_path, config=self.config)
        d = self.dataset
        self.proj = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=d.fx, fy=d.fy, cx=d.cx, cy=d.cy,
                                         W=d.width, H=d.height).transpose(0, 1).cuda()
        with open(os.path.join(self.path, "plot/trj_final.json")) as f:
            t = json.load(f)
        order = np.argsort(t["trj_id"])
        self.kf_ids = np.asarray(t["trj_id"], dtype=np.float64)[order]
        self.kf_c2w = np.asarray(t["trj_est"], dtype=np.float64)[order]
        self.slerp = Slerp(self.kf_ids, Rotation.from_matrix(self.kf_c2w[:, :3, :3]))

    def c2w(self, fid):
        """Estimated camera-to-world pose; keyframes exact, other frames interpolated."""
        k = np.searchsorted(self.kf_ids, fid)
        if k < len(self.kf_ids) and self.kf_ids[k] == fid:
            return self.kf_c2w[k]
        f = float(np.clip(fid, self.kf_ids[0], self.kf_ids[-1]))
        T = np.eye(4)
        T[:3, :3] = self.slerp([f]).as_matrix()[0]
        T[:3, 3] = [np.interp(f, self.kf_ids, self.kf_c2w[:, i, 3]) for i in range(3)]
        return T

    @torch.no_grad()
    def render(self, fid):
        cam = Camera.init_from_dataset(self.dataset, fid, self.proj, postproc=True, pose=np.linalg.inv(self.c2w(fid)))
        cam.update_RT(cam.R_gt, cam.T_gt)
        alpha = 1.0 / 65535.0 if self.is_raw else 1.0 / 255.0
        bg = torch.zeros(3, dtype=torch.float32, device="cuda:0")
        out = render(cam, self.gaussians, munchify(self.config["pipeline_params"]), bg, alpha_threshold=alpha)["render"]
        return torch.clamp(out, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()

    def gt8(self, fid):
        img, _, _ = self.dataset[fid]
        return (img.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def exposure_ratio(gt8, hdr_lin):
    """Median per-pixel luminance ratio linear(GT) / HDR over well-exposed GT pixels."""
    g = gt8 / 255.0
    lum = np.array([0.2126, 0.7152, 0.0722])
    m = (g.max(2) < 0.95) & (g.min(2) > 0.05)
    return float(np.median((srgb_to_linear(g) @ lum)[m] / np.maximum((hdr_lin @ lum)[m], 1e-6)))


def open_encoder(ffmpeg, path, w, h, fps, crf, codec):
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-an",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    if codec == "h264":
        cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-movflags", "+faststart", path]
    else:
        cmd += ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf + 10), "-row-mt", "1",
                "-deadline", "good", "-cpu-used", "2", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def process(scene, args):
    paper_fid, *names = SCENES[scene]
    runs = [Run(scene, n) for n in names]  # baseline, ours LDR, ours HDR
    assert [r.is_raw for r in runs] == [False, False, True], [r.path for r in runs]
    n_frames = len(runs[1].dataset)
    centre = CLIP_CENTER.get(scene, paper_fid)
    start = int(np.clip(centre - args.frames // 2, 0, n_frames - args.frames))
    fids = list(range(start, start + args.frames))

    base, ldr, hdr_lin, gt = [], [], [], []
    for fid in fids:
        base.append((runs[0].render(fid) * 255).astype(np.uint8))
        ldr.append((runs[1].render(fid) * 255).astype(np.uint8))
        hdr_lin.append(runs[2].render(fid))
        gt.append(runs[1].gt8(fid))

    # Display: plain sRGB curve, no gain (same encoding as the camera's sRGB stream).
    hdr = [(srgb_curve(np.clip(h, 0, 1)) * 255).astype(np.uint8) for h in hdr_lin]
    ratio = float(np.median([exposure_ratio(g, h) for g, h in zip(gt, hdr_lin)]))
    p99_scale = float(np.median([0.98 / max(np.quantile(h, 0.99), 1e-6) for h in hdr_lin]))

    # Sanity check of runs/frame against the paper figure (paper tone mapping, per-frame scale).
    chk = {}
    fig_dir = os.path.join("RawSLAM/figures", "bottles2" if scene == "bottles" else scene)
    if os.path.isdir(fig_dir):
        if paper_fid in fids:
            i = fids.index(paper_fid)
            fb, fl, fh, fg = base[i], ldr[i], hdr_lin[i], gt[i]
        else:
            fb = (runs[0].render(paper_fid) * 255).astype(np.uint8)
            fl = (runs[1].render(paper_fid) * 255).astype(np.uint8)
            fh, fg = runs[2].render(paper_fid), runs[1].gt8(paper_fid)
        h_fig = (srgb_curve(np.clip(fh * 0.98 / np.quantile(fh, 0.99), 0, 1)) * 255).astype(np.uint8)
        for key, img in (("baseline", fb), ("ldr", fl), ("hdr", h_fig), ("gt", fg)):
            ref = cv2.imread(os.path.join(fig_dir, key + ".png"))
            if ref is not None and ref.shape == img.shape:
                chk[key] = round(float(np.abs(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB).astype(int) - img).mean()), 2)

    rows = [np.hstack([b, l, h, g]) for b, l, h, g in zip(base, ldr, hdr, gt)]
    seq = rows + rows[-2:0:-1]  # forwards, then backwards (seamless loop)
    h_px, w_px = rows[0].shape[:2]

    out_dir = os.path.join(args.out, scene)
    os.makedirs(out_dir, exist_ok=True)
    encs = [open_encoder(args.ffmpeg, os.path.join(out_dir, "clip.mp4"), w_px, h_px, args.fps, args.crf, "h264"),
            open_encoder(args.ffmpeg, os.path.join(out_dir, "clip.webm"), w_px, h_px, args.fps, args.crf, "vp9")]
    for fr in seq:
        b = np.ascontiguousarray(fr).tobytes()
        for e in encs:
            e.stdin.write(b)
    for e in encs:
        e.stdin.close()
        if e.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    cv2.imwrite(os.path.join(out_dir, "poster.jpg"), cv2.cvtColor(rows[0], cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    info = {"paper_frame": paper_fid, "frames": [fids[0], fids[-1]], "runs": names,
            "hdr_display": "srgb_curve(clip(linear, 0, 1)), no gain", "gt_over_hdr_exposure": round(ratio, 3),
            "paper_p99_scale_unused": round(p99_scale, 3), "size": [w_px, h_px], "check_vs_figure_mae": chk}
    print(scene, json.dumps(info))
    del runs
    torch.cuda.empty_cache()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    ap.add_argument("--out", default="website/static/videos/qualitative")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--frames", type=int, default=90, help="frames per direction (3 s at 30 fps)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()

    meta_path = os.path.join(args.out, "qualitative.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for s in args.scenes:
        meta[s] = process(s, args)
        os.makedirs(args.out, exist_ok=True)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
