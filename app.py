import base64
import io
import json
import zipfile
from typing import List

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
import numpy as np
from PIL import Image
from scipy import ndimage

# Opsional: gunakan rembg jika terpasang
try:
  from rembg import remove as rembg_remove

  HAS_REMBG = True
except ImportError:
  HAS_REMBG = False

app = FastAPI(title="Pixel Sprite Pipeline (64x64 + 32x32)")


def ensure_alpha(
    img: Image.Image,
    bg_hex: str = "#ffffff",
    tolerance: int = 40,
    use_rembg: bool = False,
) -> Image.Image:
  """Langkah 1: Load + hapus background super cepat (<0.1 detik)."""
  img = img.convert("RGBA")

  # Jika sudah punya area transparan, langsung pakai
  arr_check = np.array(img)
  if np.any(arr_check[:, :, 3] < 250):
    return img

  # Opsional rembg (default False supaya tidak lambat/download model di CPU)
  if use_rembg and HAS_REMBG:
    try:
      out = rembg_remove(img)
      if isinstance(out, Image.Image):
        return out.convert("RGBA")
    except Exception:
      pass

  # Perkecil dulu ke max 512px agar proses hapus BG & resize jauh lebih cepat
  img.thumbnail((512, 512), Image.Resampling.LANCZOS)

  # Hapus background dengan SciPy flood fill dari tepi luar
  data = np.array(img, dtype=np.int16)
  target_rgb = tuple(int(bg_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
  dist = np.sqrt(
      (data[:, :, 0] - target_rgb[0]) ** 2
      + (data[:, :, 1] - target_rgb[1]) ** 2
      + (data[:, :, 2] - target_rgb[2]) ** 2
  )
  similar = dist <= tolerance

  labeled, _ = ndimage.label(similar)
  border_labels = np.unique(
      np.concatenate([
          labeled[0, :],
          labeled[-1, :],
          labeled[:, 0],
          labeled[:, -1],
      ])
  )
  border_labels = border_labels[border_labels != 0]
  bg_mask = np.isin(labeled, border_labels)

  data[bg_mask, 3] = 0
  return Image.fromarray(data.astype(np.uint8), "RGBA")


def build_master_palette_64() -> np.ndarray:
  """Master palette 64 warna hangat & kontras (untuk Langkah 7)."""
  hex_colors = [
      "#1a1a1a", "#2b1b17", "#3d2c28", "#5c4338", "#85624e", "#b08968", "#d4b483", "#f0e3c8",
      "#241527", "#422445", "#693b69", "#9e5e96", "#cf8ec2", "#f0c2e0", "#ffffff", "#c4c9cc",
      "#1c291f", "#2d4a30", "#457342", "#69a155", "#99cc66", "#cfeb8d", "#4d6b66", "#7da399",
      "#172438", "#243f63", "#386894", "#5696c4", "#8ac7e8", "#c2ebfa", "#4d5e7a", "#8396b3",
      "#3d1414", "#6e211b", "#a63829", "#d95b38", "#f28e4b", "#f7c46a", "#ffea99", "#b37336",
      "#472214", "#7a3e1f", "#b3622b", "#e08e45", "#f5be78", "#264026", "#426b2d", "#729c3b",
      "#261f3d", "#43346e", "#6a52a3", "#9b80d4", "#cbb8f0", "#592234", "#8f324d", "#cc4f6d",
      "#f07f92", "#ffbbc2", "#2b3d3c", "#40615d", "#639188", "#93c2b5", "#6e6e6e", "#999999",
  ]
  return np.array(
      [[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in hex_colors],
      dtype=np.float32,
  )


MASTER_PALETTE_64 = build_master_palette_64()

# Default PALETTE_OVERRIDE (dipakai jika input di UI kosong / gagal parse JSON)
PALETTE_OVERRIDE = {
    "kumbang-emas": {
        "tan_shell": ["#d4af37", "#6b8e23"],
        "cream_pronotum": ["#f0d060"],
    },
}


def _hex_to_rgb(hex_color: str) -> np.ndarray:
  h = hex_color.lstrip("#")
  return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def get_active_palette(
    filename: str, base_palette: np.ndarray, custom_override_dict: dict = None
):
  """Mencocokkan nama file dengan PALETTE_OVERRIDE (dari UI atau default)."""
  overrides = (
      custom_override_dict
      if custom_override_dict is not None
      else PALETTE_OVERRIDE
  )
  clean_name = (filename or "").lower().replace("_", "-")
  for key, groups in overrides.items():
    key_clean = key.lower().replace("_", "-")
    if key_clean in clean_name:
      extra_colors = []
      if isinstance(groups, dict):
        for _group_name, hex_list in groups.items():
          for hx in hex_list:
            extra_colors.append(_hex_to_rgb(hx))
      elif isinstance(groups, list):
        for hx in groups:
          extra_colors.append(_hex_to_rgb(hx))
      if extra_colors:
        return base_palette, np.vstack(extra_colors), key
  return base_palette, None, None


def snap_to_palette_with_override(
    img: Image.Image,
    base_palette: np.ndarray,
    override_palette: np.ndarray = None,
    override_threshold: float = 60.0,
) -> Image.Image:
  arr = np.array(img.convert("RGBA"))
  mask = arr[:, :, 3] > 0
  if not np.any(mask):
    return img

  pixels = arr[mask, :3].astype(np.float32)

  base_dists = np.sqrt(
      np.sum((pixels[:, None, :] - base_palette[None, :, :]) ** 2, axis=2)
  )
  base_idx = np.argmin(base_dists, axis=1)
  mapped = base_palette[base_idx]

  if override_palette is not None and len(override_palette) > 0:
    ov_dists = np.sqrt(
        np.sum((pixels[:, None, :] - override_palette[None, :, :]) ** 2, axis=2)
    )
    min_ov_dist = np.min(ov_dists, axis=1)
    ov_idx = np.argmin(ov_dists, axis=1)
    use_ov = min_ov_dist <= override_threshold
    mapped[use_ov] = override_palette[ov_idx[use_ov]]

  arr[mask, :3] = mapped.astype(np.uint8)
  return Image.fromarray(arr, "RGBA")


def run_9step_pipeline(
    img: Image.Image,
    footprint_tier: float = 0.75,
    num_colors: int = 24,
    outline_hex: str = "#1a1a1a",
    use_despeckle: bool = True,
    despeckle_max_px: int = 2,
    keep_largest_only: bool = False,
    alpha_threshold: int = 128,
    use_palette_snap: bool = True,
    anchor: str = "bottom-center",
    bg_hex: str = "#ffffff",
    tolerance: int = 40,
    min_connectivity: float = 0.85,
    filename: str = "",
    override_json: str = "",
    override_threshold: float = 60.0,
):
  """Menjalankan 9 langkah wajib + kontrol despeckle & keep largest component."""
  # 1. load + alpha
  img = ensure_alpha(img, bg_hex=bg_hex, tolerance=tolerance)

  # 2. autocrop ke bounding box alpha
  bbox = img.getbbox()
  if not bbox:
    raise ValueError("Gambar kosong setelah hapus background!")
  img = img.crop(bbox)

  # 3. resize ke footprint (target = round(64 * footprint_tier), resample LANCZOS)
  target = max(8, min(62, int(round(64 * footprint_tier))))
  w, h = img.size
  scale = min(target / max(1, w), target / max(1, h))
  nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
  img = img.resize((nw, nh), Image.Resampling.LANCZOS)

  # Tajamkan alpha setelah LANCZOS (bisa diturunkan ke 64-80 untuk menyelamatkan antena tipis)
  arr = np.array(img)
  alpha_mask = arr[:, :, 3] >= alpha_threshold
  arr[:, :, 3] = np.where(alpha_mask, 255, 0)

  # 4. quantize (MEDIANCUT, dither=NONE)
  rgb_img = Image.fromarray(arr[:, :, :3], "RGB").quantize(
      colors=num_colors,
      method=Image.Quantize.MEDIANCUT,
      dither=Image.Dither.NONE,
  )
  arr[:, :, :3] = np.array(rgb_img.convert("RGB"))

  # 5. outline 1px: edge = dilation(mask, 1) & ~mask -> isi warna #1a1a1a
  pad_arr = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
  mask = pad_arr[:, :, 3] > 0
  dilated = ndimage.binary_dilation(mask, iterations=1)
  edge = dilated & ~mask
  o_rgb = tuple(int(outline_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
  pad_arr[edge, 0] = o_rgb[0]
  pad_arr[edge, 1] = o_rgb[1]
  pad_arr[edge, 2] = o_rgb[2]
  pad_arr[edge, 3] = 255

  # 6. despeckle: keep largest component ATAU hapus komponen <= despeckle_max_px
  if use_despeckle:
    fg = pad_arr[:, :, 3] > 0
    lab, n = ndimage.label(fg)
    if n > 0:
      sizes = np.bincount(lab.ravel())
      if keep_largest_only and n > 1:
        largest_label = sizes[1:].argmax() + 1
        pad_arr[lab != largest_label] = (0, 0, 0, 0)
      else:
        remove_labels = np.where(sizes <= despeckle_max_px)[0]
        remove_labels = remove_labels[remove_labels != 0]
        if len(remove_labels) > 0:
          pad_arr[np.isin(lab, remove_labels)] = (0, 0, 0, 0)

  # Cek konektivitas (hard-fail): komponen terbesar harus >= 85% total pixel alpha
  fg_clean = pad_arr[:, :, 3] > 0
  total_px = int(fg_clean.sum())
  if total_px == 0:
    raise ValueError("Sprite kosong setelah despeckle!")

  lab_clean, _ = ndimage.label(fg_clean)
  sizes_clean = np.bincount(lab_clean.ravel())[1:]
  largest_px = int(sizes_clean.max()) if len(sizes_clean) > 0 else 0
  ratio = largest_px / total_px

  if ratio < min_connectivity:
    raise ValueError(
        f"Badan terfragmentasi: konektivitas {ratio:.1%} (< {min_connectivity:.0%})"
    )

  sprite = Image.fromarray(pad_arr, "RGBA")
  bbox2 = sprite.getbbox()
  if bbox2:
    sprite = sprite.crop(bbox2)

  # 7. snap palette -> master palette 64 + PALETTE_OVERRIDE dengan threshold
  applied_override = None
  if use_palette_snap:
    custom_ov = None
    if override_json.strip():
      try:
        custom_ov = json.loads(override_json)
      except Exception:
        custom_ov = None
    base_p, ov_p, applied_override = get_active_palette(
        filename, MASTER_PALETTE_64, custom_ov
    )
    sprite = snap_to_palette_with_override(
        sprite,
        base_p,
        override_palette=ov_p,
        override_threshold=override_threshold,
    )

  # 8. paste ke kanvas 64x64 (anchor: bottom-center / center)
  canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
  sw, sh = sprite.size
  if sw > 64 or sh > 64:
    s = min(64 / sw, 64 / sh)
    sprite = sprite.resize(
        (max(1, int(sw * s)), max(1, int(sh * s))), Image.Resampling.NEAREST
    )
    sw, sh = sprite.size

  paste_x = (64 - sw) // 2
  if anchor == "center":
    paste_y = (64 - sh) // 2
  else:  # bottom-center (darat)
    paste_y = max(0, 64 - sh - 1)
  canvas.paste(sprite, (paste_x, paste_y), sprite)

  # 9. export PNG 64x64 + thumbnail 32x32 (resample BOX)
  thumb32 = canvas.resize((32, 32), Image.Resampling.BOX)
  return canvas, thumb32, ratio, applied_override


def safe_filename(name: str) -> str:
  base = name.rsplit(".", 1)[0]
  return "".join(
      c if c.isalnum() or c in ("_", "-") else "_" for c in base.lower()
  ).strip("_")


@app.get("/", response_class=HTMLResponse)
async def index():
  with open("index.html", "r", encoding="utf-8") as f:
    return f.read()


@app.post("/api/preview_batch")
async def preview_batch(
    files: List[UploadFile] = File(...),
    footprint_tier: float = Form(0.75),
    num_colors: int = Form(24),
    outline_hex: str = Form("#1a1a1a"),
    use_despeckle: bool = Form(True),
    despeckle_max_px: int = Form(2),
    keep_largest_only: bool = Form(False),
    alpha_threshold: int = Form(128),
    use_palette_snap: bool = Form(True),
    anchor: str = Form("bottom-center"),
    bg_hex: str = Form("#ffffff"),
    tolerance: int = Form(40),
    override_json: str = Form(""),
    override_threshold: float = Form(60.0),
):
  results = []
  for f in files:
    raw = await f.read()
    try:
      img = Image.open(io.BytesIO(raw))
      out64, out32, ratio, applied_override = run_9step_pipeline(
          img,
          footprint_tier=footprint_tier,
          num_colors=num_colors,
          outline_hex=outline_hex,
          use_despeckle=use_despeckle,
          despeckle_max_px=despeckle_max_px,
          keep_largest_only=keep_largest_only,
          alpha_threshold=alpha_threshold,
          use_palette_snap=use_palette_snap,
          anchor=anchor,
          bg_hex=bg_hex,
          tolerance=tolerance,
          filename=f.filename or "",
          override_json=override_json,
          override_threshold=override_threshold,
      )
      b64 = io.BytesIO()
      out64.save(b64, format="PNG")
      b32 = io.BytesIO()
      out32.save(b32, format="PNG")
      badge = f" [{applied_override}]" if applied_override else ""
      results.append({
          "name": (
              f"{safe_filename(f.filename or 'sprite')} ({ratio:.0%}){badge}"
          ),
          "img64": (
              "data:image/png;base64,"
              + base64.b64encode(b64.getvalue()).decode("utf-8")
          ),
          "img32": (
              "data:image/png;base64,"
              + base64.b64encode(b32.getvalue()).decode("utf-8")
          ),
          "ratio": round(ratio, 4),
      })
    except Exception as e:
      results.append({"name": f.filename, "error": str(e)})
  return JSONResponse({"items": results, "has_rembg": HAS_REMBG})


@app.post("/api/export_zip")
async def export_zip(
    files: List[UploadFile] = File(...),
    footprint_tier: float = Form(0.75),
    num_colors: int = Form(24),
    outline_hex: str = Form("#1a1a1a"),
    use_despeckle: bool = Form(True),
    despeckle_max_px: int = Form(2),
    keep_largest_only: bool = Form(False),
    alpha_threshold: int = Form(128),
    use_palette_snap: bool = Form(True),
    anchor: str = Form("bottom-center"),
    bg_hex: str = Form("#ffffff"),
    tolerance: int = Form(40),
    override_json: str = Form(""),
    override_threshold: float = Form(60.0),
):
  zip_buf = io.BytesIO()
  with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
    for idx, f in enumerate(files):
      raw = await f.read()
      try:
        img = Image.open(io.BytesIO(raw))
        out64, out32, _, _ = run_9step_pipeline(
            img,
            footprint_tier=footprint_tier,
            num_colors=num_colors,
            outline_hex=outline_hex,
            use_despeckle=use_despeckle,
            despeckle_max_px=despeckle_max_px,
            keep_largest_only=keep_largest_only,
            alpha_threshold=alpha_threshold,
            use_palette_snap=use_palette_snap,
            anchor=anchor,
            bg_hex=bg_hex,
            tolerance=tolerance,
            filename=f.filename or "",
            override_json=override_json,
            override_threshold=override_threshold,
        )
        name = f"{idx+1:02d}_{safe_filename(f.filename or 'sprite')}"
        b64 = io.BytesIO()
        out64.save(b64, format="PNG")
        zf.writestr(f"sprites_64/{name}.png", b64.getvalue())

        b32 = io.BytesIO()
        out32.save(b32, format="PNG")
        zf.writestr(f"thumbs_32/{name}_32.png", b32.getvalue())
      except Exception:
        continue

  return Response(
      content=zip_buf.getvalue(),
      media_type="application/zip",
      headers={
          "Content-Disposition": (
              "attachment; filename=pixel_sprites_64_and_32.zip"
          )
      },
  )
