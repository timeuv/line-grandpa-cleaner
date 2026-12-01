import os
import cv2
import requests
import numpy as np
from pathlib import Path
from PIL import Image

# Global lazy instances for local model
_ocr_reader = None
_lama_model = None

def _ceil_modulo(x: int, mod: int) -> int:
    return x if x % mod == 0 else (x // mod + 1) * mod


def _download_lama_model(url: str) -> str:
    """Downloads big-lama.pt once into torch hub cache with safe directory creation."""
    from urllib.parse import urlparse
    from torch.hub import download_url_to_file, get_dir

    hub_dir = get_dir()
    model_dir = os.path.join(hub_dir, "checkpoints")
    os.makedirs(model_dir, exist_ok=True)
    filename = os.path.basename(urlparse(url).path)
    cached_file = os.path.join(model_dir, filename)
    if not os.path.exists(cached_file):
        print(f"[LaMa] Downloading model weights from {url} -> {cached_file}...")
        download_url_to_file(url, cached_file, hash_prefix=None, progress=False)
    return cached_file


def _prepare_img_and_mask(image: Image.Image, mask: Image.Image, device, pad_out_to_modulo: int = 8):
    """Self-contained LaMa tensor preprocessing (no simple-lama-inpainting dep needed)."""
    import torch

    img_np = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    img_np = np.transpose(img_np, (2, 0, 1))  # CHW

    msk_np = np.array(mask.convert("L"), dtype=np.float32) / 255.0
    msk_np = msk_np[np.newaxis, ...]  # 1HW

    _, h, w = img_np.shape
    out_h = _ceil_modulo(h, pad_out_to_modulo)
    out_w = _ceil_modulo(w, pad_out_to_modulo)
    if out_h != h or out_w != w:
        img_np = np.pad(img_np, ((0, 0), (0, out_h - h), (0, out_w - w)), mode="symmetric")
        msk_np = np.pad(msk_np, ((0, 0), (0, out_h - h), (0, out_w - w)), mode="symmetric")

    img_t = torch.from_numpy(img_np).unsqueeze(0).to(device)
    msk_t = (torch.from_numpy(msk_np).unsqueeze(0).to(device) > 0).float()
    return img_t, msk_t


class SafeSimpleLama:
    """
    Self-contained Big-LaMa Inpainting wrapper.
    Defaults to CPU so it runs safely in ZeroGPU main web process without
    touching CUDA or consuming ZeroGPU quota.
    """
    def __init__(self, device: str = "cpu"):
        try:
            import torch
        except ImportError:
            raise RuntimeError("PyTorch is not installed in this environment.")

        self.device = torch.device(device)
        model_url = os.environ.get(
            "LAMA_MODEL_URL",
            "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
        )
        model_path = _download_lama_model(model_url)
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()
        self.model.to(self.device)

    def __call__(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        import torch
        orig_w, orig_h = image.size
        img_t, mask_t = _prepare_img_and_mask(image, mask, self.device)

        with torch.inference_mode():
            inpainted = self.model(img_t, mask_t)
            cur_res = inpainted[0].permute(1, 2, 0).detach().cpu().numpy()
            cur_res = np.clip(cur_res * 255, 0, 255).astype(np.uint8)
            res_img = Image.fromarray(cur_res)
            return res_img.crop((0, 0, orig_w, orig_h))


def inpaint_crop_regions(
    pil_img: Image.Image,
    mask_pil: Image.Image,
    lama: SafeSimpleLama,
    max_crop_side: int = 768,
) -> Image.Image:
    """
    Fast, crisp Crop-Inpaint pipeline:
    1. Finds connected mask components and expands each with generous visual context.
    2. Merges overlapping context windows so nearby lines inpaint together cleanly.
    3. Runs Big-LaMa only on the local crop (3-5x faster on CPU).
    4. Composites ONLY the feathered mask area back onto the untouched original image.
    """
    w, h = pil_img.size
    mask_np = (np.array(mask_pil.convert("L")) > 127).astype(np.uint8) * 255
    if np.count_nonzero(mask_np) == 0:
        return pil_img.copy()

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)
    boxes = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 4:
            continue
        margin = max(80, int(max(bw, bh) * 0.55))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(w, x + bw + margin)
        y2 = min(h, y + bh + margin)
        boxes.append([x1, y1, x2, y2])

    if not boxes:
        return pil_img.copy()

    # Merge overlapping context boxes
    merged = True
    while merged:
        merged = False
        new_boxes = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            bx1, by1, bx2, by2 = boxes[i]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                ox1, oy1, ox2, oy2 = boxes[j]
                if not (ox2 < bx1 or ox1 > bx2 or oy2 < by1 or oy1 > by2):
                    bx1 = min(bx1, ox1)
                    by1 = min(by1, oy1)
                    bx2 = max(bx2, ox2)
                    by2 = max(by2, oy2)
                    used[j] = True
                    merged = True
            new_boxes.append([bx1, by1, bx2, by2])
        boxes = new_boxes

    result_np = np.array(pil_img.convert("RGB"), dtype=np.float32)

    for x1, y1, x2, y2 in boxes:
        crop_w, crop_h = x2 - x1, y2 - y1
        crop_img = Image.fromarray(result_np[y1:y2, x1:x2].astype(np.uint8))
        crop_msk_np = mask_np[y1:y2, x1:x2]
        crop_msk = Image.fromarray(crop_msk_np, mode="L")

        # Downscale only very large crops for fast CPU execution
        longest = max(crop_w, crop_h)
        if longest > max_crop_side:
            scale = max_crop_side / float(longest)
            sw = max(16, int(crop_w * scale))
            sh = max(16, int(crop_h * scale))
            in_img = crop_img.resize((sw, sh), Image.LANCZOS)
            in_msk = crop_msk.resize((sw, sh), Image.NEAREST)
            out_crop = lama(in_img, in_msk).resize((crop_w, crop_h), Image.LANCZOS)
        else:
            out_crop = lama(crop_img, crop_msk)

        # Soft-feather mask edges slightly so pasted region blends invisibly
        soft_mask = cv2.GaussianBlur(crop_msk_np.astype(np.float32) / 255.0, (7, 7), 0)
        # Ensure interior of mask remains 100% replaced (no ghost text)
        alpha = np.maximum(crop_msk_np.astype(np.float32) / 255.0, soft_mask)[..., np.newaxis]

        out_np = np.array(out_crop, dtype=np.float32)
        orig_slice = result_np[y1:y2, x1:x2]
        result_np[y1:y2, x1:x2] = orig_slice * (1.0 - alpha) + out_np * alpha

    return Image.fromarray(np.clip(result_np, 0, 255).astype(np.uint8))

def get_ocr_reader():
    """Lazy load EasyOCR reader with Thai and English support (optional)"""
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            print("[AI Local] Initializing EasyOCR (Thai & English)...")
            _ocr_reader = easyocr.Reader(['th', 'en'], gpu=False)
            print("[AI Local] EasyOCR initialized successfully.")
        except Exception as e:
            print(f"[AI Warning] EasyOCR not available or failed to load: {e}")
            _ocr_reader = False
    return _ocr_reader

def get_lama_model():
    """Lazy load SafeSimpleLama inpainting model (optional)"""
    global _lama_model
    if _lama_model is None:
        try:
            print("[AI Local] Initializing SafeSimpleLama model...")
            _lama_model = SafeSimpleLama()
            print("[AI Local] SafeSimpleLama model loaded successfully.")
        except Exception as e:
            print(f"[AI Warning] SafeSimpleLama not available or failed to load: {e}")
            _lama_model = False
    return _lama_model

def generate_cloud_text_mask(input_image_path: str, temp_mask_path: str) -> bool:
    """
    Uses Gemini 3.5 Flash Lite (Cloud AI, 0 local RAM) to detect all text boxes
    and creates a binary mask for SnapEdit.
    Returns True if text was detected, False if no text was found.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key:
        print("[Mask AI] No GEMINI_API_KEY available. Falling back to local OCR mask...")
        mask = generate_auto_text_mask(input_image_path, dilation_px=12)
        if np.count_nonzero(mask) == 0:
            return False
        Image.fromarray(mask).save(temp_mask_path)
        return True

    try:
        import io
        import re
        import json
        import time
        import base64
        from PIL import ImageDraw

        pil_img = Image.open(input_image_path).convert("RGB")
        w, h = pil_img.size

        # Send a compact JPEG preview (max 768px) over REST for fast, reliable detection
        preview = pil_img.copy()
        preview.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        preview.save(buf, format="JPEG", quality=85)
        b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = """Locate all text, words, captions, or typography overlaid on this image.
Return ONLY a valid JSON array of objects where each item has "box_2d": [ymin, xmin, ymax, xmax] (normalized from 0 to 1000) and "label": the text.
Include any drop shadows, outlines, highlights, or badge pills directly behind the text.
If there is NO text at all, return []."""

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        models_to_try = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
        boxes = None

        for m_name in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent?key={gemini_key}"
            for attempt in range(2):
                try:
                    res = requests.post(url, json=payload, timeout=12)
                    if res.status_code == 200:
                        candidates = res.json().get("candidates", [])
                        text_out = ""
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            if parts:
                                text_out = parts[0].get("text", "")
                        m = re.search(r"\[.*\]", text_out, re.DOTALL)
                        boxes = json.loads(m.group(0)) if m else []
                        break
                    elif res.status_code == 429:
                        print(f"[Mask AI] {m_name} rate limited (429), retrying...")
                        time.sleep(1.5)
                    else:
                        print(f"[Mask AI] {m_name} HTTP {res.status_code}: {res.text[:160]}")
                        break
                except Exception as ex:
                    print(f"[Mask AI] {m_name} attempt {attempt+1} error: {ex}")
                    time.sleep(1)
            if boxes is not None:
                break

        if not boxes:
            print("[Mask AI] No text detected in this image.")
            return False

        print(f"[Mask AI] Detected {len(boxes)} text region(s):")
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        padding = max(12, int(min(w, h) * 0.018))

        for item in boxes:
            box = item.get("box_2d")
            if not box or len(box) != 4:
                continue
            ymin, xmin, ymax, xmax = box
            top = max(0, int(ymin * h / 1000) - padding)
            left = max(0, int(xmin * w / 1000) - padding)
            bottom = min(h, int(ymax * h / 1000) + padding)
            right = min(w, int(xmax * w / 1000) + padding)
            draw.rectangle([left, top, right, bottom], fill=255)
            print(f"  - Region: [{left}, {top}, {right}, {bottom}] -> '{item.get('label')}'")

        mask.save(temp_mask_path)
        return True

    except Exception as e:
        print(f"[Mask AI Error] {e}. Trying local fallback mask...")
        mask = generate_auto_text_mask(input_image_path, dilation_px=12)
        if np.count_nonzero(mask) == 0:
            return False
        Image.fromarray(mask).save(temp_mask_path)
        return True

def generate_auto_text_mask(input_image_path: str, dilation_px: int = 10) -> np.ndarray:
    """
    Detects all text regions (Thai/English) and returns a binary mask
    covering the text strokes and drop shadows (if local EasyOCR is available).
    """
    pil_img = Image.open(input_image_path).convert('RGB')
    width, height = pil_img.size
    img_np = np.array(pil_img)
    mask = np.zeros((height, width), dtype=np.uint8)

    reader = get_ocr_reader()
    if not reader:
        return mask

    results = reader.readtext(img_np)
    for bbox, text, prob in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    if np.count_nonzero(mask) > 0 and dilation_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation_px, dilation_px))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask

# =========================================================================
# ENGINE 0: Gemini Cloud Mask + Big-LaMa Crop-Inpaint (100% FREE, SOTA)
# =========================================================================
def remove_text_gemini_lama(input_image_path: str, output_image_path: str) -> bool:
    """
    100% Free Forever pipeline:
    1. Gemini Flash Lite detects exact Thai/English text boxes (0 local RAM, Free Tier).
    2. Self-contained Big-LaMa inpaints ONLY local crop windows around text on CPU
       and seamlessly alpha-blends back onto the crisp original image.
    """
    import uuid
    import time

    temp_mask_path = str(Path(output_image_path).parent / f"temp_mask_{uuid.uuid4().hex[:8]}.png")
    t0 = time.perf_counter()

    try:
        has_text = generate_cloud_text_mask(input_image_path, temp_mask_path)
        if not has_text:
            print("[Gemini+LaMa] No text detected in image. Keeping original.")
            Image.open(input_image_path).convert("RGB").save(output_image_path, "JPEG", quality=95)
            return True

        t_mask = time.perf_counter() - t0
        lama = get_lama_model()
        if not lama:
            print("[Gemini+LaMa] Big-LaMa model unavailable.")
            return False

        pil_img = Image.open(input_image_path).convert("RGB")
        mask_pil = Image.open(temp_mask_path).convert("L")
        cleaned_img = inpaint_crop_regions(pil_img, mask_pil, lama)
        cleaned_img.save(output_image_path, "JPEG", quality=95)
        t_total = time.perf_counter() - t0
        print(f"[Gemini+LaMa] Success! mask={t_mask:.2f}s, total={t_total:.2f}s -> {output_image_path}")
        return True

    except Exception as e:
        print(f"[Gemini+LaMa Exception] {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        if os.path.exists(temp_mask_path):
            try:
                os.remove(temp_mask_path)
            except Exception:
                pass


# =========================================================================
# ENGINE 1: SnapEdit Text Removal API (Cloud AI + Cloud Mask - 1 Credit)
# =========================================================================
def remove_text_snapedit(input_image_path: str, output_image_path: str, api_key: str = None) -> bool:
    """
    Uses Gemini Cloud AI for text detection + SnapEdit Cloud AI for text removal.
    100% Cloud-based: Uses exactly 1 SnapEdit credit, ~50MB RAM, 0 PyTorch in RAM.
    """
    import uuid
    key = api_key or os.getenv("SNAPEDIT_API_KEY", "")
    if not key:
        print("[SnapEdit] No API Key provided.")
        return False

    temp_mask_path = str(Path(output_image_path).parent / f"temp_mask_{uuid.uuid4().hex[:8]}.png")

    try:
        # Step 1: Detect text coordinates via Gemini Cloud AI (Free, 0 RAM)
        has_text = generate_cloud_text_mask(input_image_path, temp_mask_path)
        if not has_text:
            print("[SnapEdit] No text detected in image. Keeping original.")
            Image.open(input_image_path).save(output_image_path, "JPEG", quality=95)
            return True

        # Step 2: Inpaint and remove text via SnapEdit API
        from snapedit import SnapEdit
        client = SnapEdit(api_key=key)

        print("[SnapEdit] Calling SnapEdit remove.text API (1 credit)...")
        res = client.remove.text(input_image=input_image_path, input_mask=temp_mask_path)

        if res.data and res.data[0].url:
            cleaned_url = res.data[0].url
            dl = requests.get(cleaned_url, timeout=30)
            with open(output_image_path, "wb") as f_out:
                f_out.write(dl.content)
            print(f"[SnapEdit] Success! Saved cleaned image to {output_image_path}")
            return True
        else:
            print(f"[SnapEdit Error] No image returned in result: {res}")
            return False

    except Exception as e:
        print(f"[SnapEdit Exception] {e}")
        return False
    finally:
        if os.path.exists(temp_mask_path):
            try:
                os.remove(temp_mask_path)
            except Exception:
                pass

# =========================================================================
# ENGINE 2: ClipDrop Text Removal API (Studio Quality, Commercial SOTA)
# =========================================================================
def remove_text_clipdrop(input_image_path: str, output_image_path: str, api_key: str = None) -> bool:
    """
    Calls ClipDrop Text Removal API (https://clipdrop.co/apis/docs/remove-text)
    """
    key = api_key or os.getenv("CLIPDROP_API_KEY", "")
    if not key:
        print("[ClipDrop] No API Key provided.")
        return False

    url = "https://clipdrop-api.co/remove-text/v1"
    headers = {"x-api-key": key}

    try:
        print("[ClipDrop] Calling ClipDrop Remove-Text API...")
        with open(input_image_path, "rb") as f:
            files = {"image_file": (os.path.basename(input_image_path), f, "image/jpeg")}
            res = requests.post(url, headers=headers, files=files, timeout=40)

        if res.status_code == 200:
            with open(output_image_path, "wb") as f_out:
                f_out.write(res.content)
            print(f"[ClipDrop] Success! Saved cleaned image to {output_image_path}")
            return True
        else:
            print(f"[ClipDrop Error] Status: {res.status_code}, Response: {res.text}")
            return False
    except Exception as e:
        print(f"[ClipDrop Exception] {e}")
        return False

# =========================================================================
# ENGINE 3: Enhanced Local AI with Stroke-Level Masking + LaMa
# =========================================================================
def extract_character_strokes(crop_bgr: np.ndarray) -> np.ndarray:
    """Extracts pixel-level character strokes from a bounding box crop"""
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return np.ones((h, w), dtype=np.uint8) * 255

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    ksize = max(11, (min(h, w) // 3) * 2 + 1)
    if ksize % 2 == 0:
        ksize += 1

    bg = cv2.medianBlur(gray, min(ksize, 51))
    diff = cv2.absdiff(gray, bg)
    _, thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(gray, 50, 150)
    combined = cv2.bitwise_or(thresh, edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    stroke_mask = cv2.dilate(combined, kernel, iterations=1)

    if np.count_nonzero(stroke_mask) < (h * w * 0.05):
        return np.ones((h, w), dtype=np.uint8) * 255

    return stroke_mask

def remove_text_local_stroke(input_image_path: str, output_image_path: str) -> bool:
    """Enhanced local AI pipeline with stroke-level masking + LaMa"""
    try:
        pil_img = Image.open(input_image_path).convert('RGB')
        width, height = pil_img.size
        img_np = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        reader = get_ocr_reader()
        mask = np.zeros((height, width), dtype=np.uint8)
        has_text = False

        if reader:
            print(f"[AI Local] Detecting text in image ({width}x{height})...")
            results = reader.readtext(img_np)
            print(f"[AI Local] Detected {len(results)} text region(s).")

            for bbox, text, prob in results:
                pts = np.array(bbox, dtype=np.int32)
                x_min = max(0, int(np.min(pts[:, 0])))
                x_max = min(width, int(np.max(pts[:, 0])))
                y_min = max(0, int(np.min(pts[:, 1])))
                y_max = min(height, int(np.max(pts[:, 1])))

                if x_max > x_min and y_max > y_min:
                    crop = img_bgr[y_min:y_max, x_min:x_max]
                    stroke_mask = extract_character_strokes(crop)
                    mask[y_min:y_max, x_min:x_max] = cv2.bitwise_or(
                        mask[y_min:y_max, x_min:x_max], stroke_mask
                    )
                    has_text = True
                    print(f"  - Cleaned stroke region for: '{text}' (conf: {prob:.2f})")

        if not has_text:
            print("[AI Local] No text detected. Saving original image.")
            pil_img.save(output_image_path, "JPEG", quality=95)
            return True

        lama = get_lama_model()
        if lama:
            print("[AI Local] Inpainting with LaMa (Stroke-accurate)...")
            mask_pil = Image.fromarray(mask).convert('L')
            cleaned_img = lama(pil_img, mask_pil)
            cleaned_img.save(output_image_path, "JPEG", quality=95)
            print(f"[AI Local] Saved stroke-cleaned image to: {output_image_path}")
            return True
        else:
            print("[AI Local] Inpainting with OpenCV fallback...")
            inpainted = cv2.inpaint(img_bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_NS)
            cv2.imwrite(output_image_path, inpainted)
            print(f"[AI Local] Saved OpenCV inpainted image to: {output_image_path}")
            return True

    except Exception as e:
        print(f"[AI Local Error] {e}")
        import traceback
        traceback.print_exc()
        return False

# =========================================================================
# Unified Dispatcher
# =========================================================================
def remove_text_from_image(
    input_image_path: str,
    output_image_path: str,
    engine: str = "auto"
) -> bool:
    selected_engine = os.getenv("TEXT_REMOVAL_ENGINE", engine).lower()

    if selected_engine in ("gemini_lama", "lama", "free"):
        if remove_text_gemini_lama(input_image_path, output_image_path):
            return True
        print("[Fallback] Gemini+LaMa failed, trying local stroke engine...")

    elif selected_engine == "snapedit":
        if remove_text_snapedit(input_image_path, output_image_path):
            return True
        print("[Fallback] SnapEdit failed, trying Gemini+LaMa engine...")
        if remove_text_gemini_lama(input_image_path, output_image_path):
            return True

    elif selected_engine == "clipdrop":
        if remove_text_clipdrop(input_image_path, output_image_path):
            return True
        print("[Fallback] ClipDrop failed, trying Gemini+LaMa engine...")
        if remove_text_gemini_lama(input_image_path, output_image_path):
            return True

    elif selected_engine == "local_stroke":
        return remove_text_local_stroke(input_image_path, output_image_path)

    # 'auto' mode: prefer 100% Free Gemini+LaMa if PyTorch is available
    if remove_text_gemini_lama(input_image_path, output_image_path):
        return True

    if os.getenv("SNAPEDIT_API_KEY"):
        print("[Engine Auto] Using SnapEdit API...")
        if remove_text_snapedit(input_image_path, output_image_path):
            return True

    if os.getenv("CLIPDROP_API_KEY"):
        print("[Engine Auto] Using ClipDrop API...")
        if remove_text_clipdrop(input_image_path, output_image_path):
            return True

    print("[Engine Auto] Using Enhanced Local Stroke AI...")
    return remove_text_local_stroke(input_image_path, output_image_path)
