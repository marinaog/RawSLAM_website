# RawSLAM project page

Static site (no build step). Self-contained: copy this folder to its own repository
(or to `docs/` of the code repository) and enable GitHub Pages.

## Preview locally

The interactive viewer reads video pixels, which browsers block for `file://` pages,
so serve the folder over HTTP:

```bash
cd website && python -m http.server 8000   # open http://localhost:8000
```

## Before publishing

- `static/js/config.js`: code / dataset links, the per-scene download pattern of the dataset
  cards (`RAWSLAM_SCENE_URL`), and the Hugging Face + GitHub ids used in the download commands.
  Empty links show as "soon"; until the dataset link is set the scene cards open the download guide.
- Search both HTML files for `TODO` and `note-todo` (dashed yellow boxes on the docs page).
- Funding / acknowledgements in the footer of `index.html`.

## Regenerating assets (run from the repository root, MonoGS env)

```bash
# social preview image + dataset scene thumbnails (frames set in THUMB_FRAMES)
python website/tools/prepare_assets.py [og] [thumbs]

# qualitative grid: one 3 s forwards/backwards clip per scene, MonoGS | Ours LDR | Ours HDR | GT
# (needs a GPU, the trained runs, the dataset, and an ffmpeg with libx264/libvpx-vp9)
python website/tools/render_qualitative.py --ffmpeg /path/to/ffmpeg [--scenes coffee kitchen]

# overview LDR/HDR fly-through videos
python website/tools/render_flythrough.py --scene christmas \
  --hdr_run results/datasets_rawslam/christmas/short_901_1006christmas_raw_l1reinhard_logexp_max_grad_weight_ssimTrue \
  --ldr_run results/datasets_rawslam/christmas/short_901_1006christmas_srgb_l1reinhard_logexp_max_grad_weight \
  --ffmpeg /path/to/ffmpeg
```

To add a scene to the overview viewer, render it and add a `data-scene` button in `index.html`.
The runs and frames of the qualitative grid are listed in `SCENES` in `render_qualitative.py`
(the same runs and frames as the paper's qualitative figures). Clips are centred on the paper frame
except where `CLIP_CENTER` says otherwise (candles: frame 1240). Ours (HDR) is displayed with the plain
sRGB curve and no gain, like the camera's sRGB stream, not with the paper's 99th-percentile stretch.

Browsers (and GitHub Pages, `max-age=600`) cache files by URL. After changing a file, bump its `?v=`
suffix in the HTML so visitors get the new version: `style.css?v=` / `*.js?v=` in both pages after a
CSS/JS change, and the qualitative `poster`/`data-src` URLs in `index.html` after re-rendering clips.
