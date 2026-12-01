import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import spaces  # MUST be imported before torch / any CUDA-touching library

import time
import uuid
import hmac
import json
import hashlib
import base64
import requests
from pathlib import Path

from gradio import Server
from fastapi import Request, Header, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
from dotenv import load_dotenv

from text_cleaner import remove_text_from_image, get_lama_model
from conversation_helper import get_grandson_reply, get_sticker_reply
import slip_manager
import expense_tracker

# Load .env if present (local dev); on HF Spaces secrets/vars come from environment
load_dotenv()

LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET", "")
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")


def get_base_url() -> str:
    url = os.getenv("BASE_URL", "https://timehiro-line-grandpa-cleaner.hf.space")
    return url.strip("'\"").rstrip("/")


# Setup directory for serving processed images (using /images/ to avoid colliding with Gradio /static)
STATIC_DIR = Path(__file__).parent / "cleaned_images"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Preload Big-LaMa weights on CPU at startup so first LINE message is fast (no CUDA touched)
print("[Startup] Preloading Big-LaMa (CPU) weights...")
get_lama_model()

app = Server(title="LINE Grandpa Photo Cleaner Bot")


@spaces.GPU(duration=5)
def _noop_gpu() -> str:
    return "ok"


@app.api(name="gpu_check", api_visibility="private")
def gpu_check() -> str:
    """ZeroGPU registration hook (LINE bot runs 100% on CPU with 0 GPU quota used)."""
    return _noop_gpu()


def verify_line_signature(body_bytes: bytes, signature: str, secret: str) -> bool:
    """Verifies that the request came from LINE Developers webhook."""
    if not secret:
        return True
    if not signature:
        return False
    hash_val = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).digest()
    expected_signature = base64.b64encode(hash_val).decode("utf-8")
    return hmac.compare_digest(expected_signature, signature)


def start_line_loading_animation(chat_id: str):
    """Displays native LINE loading animation (three bouncing dots) in chat."""
    if not LINE_CHANNEL_ACCESS_TOKEN or not chat_id:
        return
    try:
        url = "https://api.line.me/v2/bot/chat/loading/start"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
        }
        payload = {"chatId": chat_id, "loadingSeconds": 60}
        requests.post(url, json=payload, headers=headers, timeout=5)
    except Exception as e:
        print(f"[LINE] Error showing loading animation: {e}")


def reply_line_messages(reply_token: str, messages: list):
    """Sends reply messages using LINE Reply API (100% Free & Unlimited)."""
    if not LINE_CHANNEL_ACCESS_TOKEN or not reply_token:
        return
    try:
        url = "https://api.line.me/v2/bot/message/reply"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}",
        }
        payload = {
            "replyToken": reply_token,
            "messages": messages,
        }
        res = requests.post(url, json=payload, headers=headers, timeout=15)
        if res.status_code != 200:
            print(f"[LINE Reply Error] Status: {res.status_code}, Body: {res.text}")
        else:
            print(f"[LINE Reply] Successfully sent {len(messages)} message(s).")
    except Exception as e:
        print(f"[LINE Reply Exception] {e}")


def download_line_image(message_id: str, dest_path: str, max_retries: int = 3) -> bool:
    """Downloads an image sent by the user via LINE Data API."""
    url = f"https://api-data.line.me/v2/bot/message/{message_id}/content"
    headers = {"Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"}

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[LINE Download] Attempt {attempt}/{max_retries} for message {message_id}...")
            res = requests.get(url, headers=headers, stream=True, timeout=45)
            if res.status_code == 200:
                with open(dest_path, "wb") as f:
                    for chunk in res.iter_content(chunk_size=16384):
                        if chunk:
                            f.write(chunk)
                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                    print(f"[LINE Download] Success! ({os.path.getsize(dest_path)} bytes)")
                    return True
                print("[LINE Download Warning] Downloaded file is empty, retrying...")
            else:
                print(f"[LINE Download Warning] Status: {res.status_code}, Response: {res.text[:200]}")
        except Exception as e:
            print(f"[LINE Download Exception] Attempt {attempt} error: {e}")

        if attempt < max_retries:
            time.sleep(1.5 * attempt)

    print(f"[LINE Download Error] All {max_retries} download attempts failed.")
    return False


def cleanup_old_files():
    """Removes processed files older than 2 hours to keep disk clean."""
    now = time.time()
    for file_path in STATIC_DIR.glob("*.*"):
        try:
            if now - file_path.stat().st_mtime > 7200:
                file_path.unlink(missing_ok=True)
        except Exception:
            pass


@app.api_route("/health", methods=["GET", "HEAD"])
@app.api_route("/ping", methods=["GET", "HEAD"])
async def health_check():
    return {
        "status": "ok",
        "engine": os.getenv("TEXT_REMOVAL_ENGINE", "gemini_lama"),
        "lama_ready": get_lama_model() is not False,
    }


@app.api_route("/images/{filename}", methods=["GET", "HEAD"])
async def serve_cleaned_image(filename: str):
    # Prevent path traversal
    safe_name = Path(filename).name
    target = STATIC_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(str(target), media_type="image/jpeg")


@app.post("/test-clean")
async def test_clean_image(
    file: UploadFile = File(...),
    x_test_secret: str = Header(None),
):
    """Protected smoke-test endpoint (requires LINE_CHANNEL_SECRET header)."""
    if not LINE_CHANNEL_SECRET or not x_test_secret or not hmac.compare_digest(x_test_secret, LINE_CHANNEL_SECRET):
        raise HTTPException(status_code=403, detail="Forbidden")

    uid = uuid.uuid4().hex[:10]
    raw_path = str(STATIC_DIR / f"test_raw_{uid}.jpg")
    out_path = str(STATIC_DIR / f"test_clean_{uid}.jpg")
    try:
        content = await file.read()
        with open(raw_path, "wb") as f:
            f.write(content)
        ok = remove_text_from_image(raw_path, out_path)
        if not ok or not os.path.exists(out_path):
            raise HTTPException(status_code=500, detail="Text removal failed")
        return FileResponse(out_path, media_type="image/jpeg")
    finally:
        if os.path.exists(raw_path):
            try:
                os.remove(raw_path)
            except Exception:
                pass


@app.get("/", response_class=HTMLResponse)
async def home():
    base_url = get_base_url()
    is_ready = bool(LINE_CHANNEL_SECRET and LINE_CHANNEL_ACCESS_TOKEN and base_url)
    status_color = "#10b981" if is_ready else "#f59e0b"
    status_text = "พร้อมใช้งาน (Online & 100% Free)" if is_ready else "รอการตั้งค่า LINE Keys"
    engine_name = os.getenv("TEXT_REMOVAL_ENGINE", "gemini_lama")

    return f"""
    <!DOCTYPE html>
    <html lang="th">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>LINE Grandpa Photo Cleaner AI (100% Free)</title>
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: #0f172a;
                color: #f8fafc;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
                margin: 0;
                padding: 20px;
                box-sizing: border-box;
            }}
            .card {{
                background: #1e293b;
                border-radius: 16px;
                padding: 32px;
                max-width: 600px;
                width: 100%;
                box-shadow: 0 10px 25px rgba(0,0,0,0.5);
                border: 1px solid #334155;
            }}
            h1 {{ margin-top: 0; font-size: 24px; }}
            .badge {{
                display: inline-block;
                padding: 6px 12px;
                border-radius: 9999px;
                font-size: 13px;
                font-weight: 600;
                background: {status_color}20;
                color: {status_color};
                border: 1px solid {status_color};
                margin-bottom: 20px;
            }}
            .info-item {{
                background: #0f172a;
                padding: 12px 16px;
                border-radius: 8px;
                margin-bottom: 12px;
                font-size: 14px;
                border: 1px solid #334155;
            }}
            .info-item strong {{
                color: #94a3b8;
                display: block;
                font-size: 12px;
                text-transform: uppercase;
                margin-bottom: 4px;
            }}
            code {{ color: #38bdf8; font-family: monospace; }}
            .footer {{
                margin-top: 24px;
                font-size: 13px;
                color: #64748b;
                text-align: center;
            }}
        </style>
    </head>
    <body>
        <div class="card">
            <h1>🌸 บอทหลานช่วยลบข้อความในรูปภาพ</h1>
            <div class="badge">{status_text}</div>

            <div class="info-item">
                <strong>Webhook URL สำหรับใส่ใน LINE Developers:</strong>
                <code>{base_url}/callback</code>
            </div>

            <div class="info-item">
                <strong>สถานะการเชื่อมต่อ:</strong>
                <div>LINE Access Token: {'✅ ตั้งค่าแล้ว' if LINE_CHANNEL_ACCESS_TOKEN else '❌ ยังไม่ได้ใส่'}</div>
                <div>LINE Channel Secret: {'✅ ตั้งค่าแล้ว' if LINE_CHANNEL_SECRET else '❌ ยังไม่ได้ใส่'}</div>
                <div>Public BASE_URL: {'✅ ' + base_url if base_url else '❌ ยังไม่ได้ใส่'}</div>
                <div>ลบตัวหนังสือในรูป: ✅ Gemini Mask + Big-LaMa ({engine_name}) — ฟรี 100%</div>
                <div>ระบบอ่านสลิปเงินช่วยเหลือ (Gemini): {'✅ เปิดใช้งาน' if os.getenv('GEMINI_API_KEY') else '❌ ยังไม่ได้ใส่'}</div>
                <div>สมุดบันทึกรายรับ-รายจ่าย (LINE): ✅ พร้อมใช้งานในแชททันที</div>
            </div>

            <div class="footer">
                0 บาท/เดือน ตลอดชีพ • Gemini Flash Lite + Big-LaMa on Hugging Face Spaces
            </div>
        </div>
    </body>
    </html>
    """


def process_image_and_reply(image_id: str, reply_token: str, chat_id: str):
    """Background processor for image inpainting or bank slip / receipt tracking."""
    base_url = get_base_url()
    unique_id = uuid.uuid4().hex[:10]
    raw_img_path = str(STATIC_DIR / f"raw_{unique_id}.jpg")
    cleaned_img_path = str(STATIC_DIR / f"clean_{unique_id}.jpg")

    # 1. Download image from LINE
    if not download_line_image(image_id, raw_img_path):
        reply_line_messages(reply_token, [
            {"type": "text", "text": "ขออภัยครับผม หลานดาวน์โหลดรูปภาพไม่สำเร็จ รบกวนลองส่งใหม่อีกครั้งนะครับผม 🙏"}
        ])
        return

    # 2. Check if the image is a bank transfer slip
    try:
        slip_summary = slip_manager.process_slip(raw_img_path, user_id=chat_id)
        if slip_summary:
            print(f"[SlipManager] Successfully processed bank slip for {chat_id}")
            reply_line_messages(reply_token, [{"type": "text", "text": slip_summary}])
            try:
                os.remove(raw_img_path)
            except Exception:
                pass
            return
    except Exception as e:
        print(f"[SlipManager Error] {e}")

    # 2.5 Check if the image is a store receipt or bill
    try:
        receipt_summary = expense_tracker.handle_receipt_image(raw_img_path)
        if receipt_summary:
            print(f"[ExpenseTracker] Successfully processed receipt for {chat_id}")
            reply_line_messages(reply_token, [{"type": "text", "text": receipt_summary}])
            try:
                os.remove(raw_img_path)
            except Exception:
                pass
            return
    except Exception as e:
        print(f"[ExpenseTracker Error] {e}")

    # 3. Not a slip/receipt -> Process as greeting/nature photo text removal
    cleaned_success = remove_text_from_image(raw_img_path, cleaned_img_path)

    try:
        os.remove(raw_img_path)
    except Exception:
        pass

    if not cleaned_success or not os.path.exists(cleaned_img_path):
        reply_line_messages(reply_token, [
            {"type": "text", "text": "ขออภัยครับผม หลานพบปัญหาในการประมวลผลภาพ รบกวนลองส่งใหม่อีกรอบนะครับผม ❤️"}
        ])
        return

    # 4. Construct public image URL
    image_url = f"{base_url}/images/clean_{unique_id}.jpg"
    print(f"[LINE Reply] Sending cleaned image back: {image_url}")

    messages = [
        {
            "type": "text",
            "text": "เรียบร้อยแล้วครับผม! หลานลบข้อความในรูปให้สะอาดเรียบร้อยครับ ❤️✨",
        },
        {
            "type": "image",
            "originalContentUrl": image_url,
            "previewImageUrl": image_url,
        },
    ]

    reply_line_messages(reply_token, messages)
    cleanup_old_files()


@app.post("/callback")
@app.post("/webhook")
async def line_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_line_signature: str = Header(None),
):
    body_bytes = await request.body()
    body_text = body_bytes.decode("utf-8")

    # Strict signature verification when secret is configured
    if LINE_CHANNEL_SECRET:
        if not verify_line_signature(body_bytes, x_line_signature or "", LINE_CHANNEL_SECRET):
            print("[LINE Security] Signature verification failed.")
            raise HTTPException(status_code=400, detail="Invalid signature")

    try:
        data = json.loads(body_text)
    except Exception:
        return {"status": "ok"}

    events = data.get("events", [])
    for event in events:
        event_type = event.get("type")
        reply_token = event.get("replyToken")
        source = event.get("source", {})
        user_id = source.get("userId", "")

        if event_type == "message":
            msg = event.get("message", {})
            msg_type = msg.get("type")

            if msg_type == "image":
                image_id = msg.get("id")
                start_line_loading_animation(user_id)
                background_tasks.add_task(process_image_and_reply, image_id, reply_token, user_id)

            elif msg_type == "text":
                user_text = msg.get("text", "")
                slip_cmd_reply = slip_manager.handle_text_command(user_text, user_id=user_id)
                if slip_cmd_reply:
                    reply_line_messages(reply_token, [{"type": "text", "text": slip_cmd_reply}])
                else:
                    expense_reply = expense_tracker.handle_expense_text(user_text)
                    if expense_reply:
                        reply_line_messages(reply_token, [{"type": "text", "text": expense_reply}])
                    else:
                        reply_text = get_grandson_reply(user_text)
                        reply_line_messages(reply_token, [{"type": "text", "text": reply_text}])

            elif msg_type == "sticker":
                reply_text = get_sticker_reply()
                reply_line_messages(reply_token, [{"type": "text", "text": reply_text}])

            else:
                reply_line_messages(reply_token, [
                    {"type": "text", "text": "ส่งรูปภาพที่ต้องการให้หลานลบข้อความมาได้เลยนะคร้าบผม หลานรอทำให้ครับ ❤️"}
                ])

    return {"status": "ok"}


demo = app

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
