import os
import json
import time
import uuid
import struct
import asyncio
import threading
import subprocess
from pathlib import Path

import cv2
import numpy as np
import gradio as gr
import websockets
import yt_dlp
import imageio_ffmpeg
from PIL import Image
from gradio_client import Client
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, JSONResponse
import uvicorn

MCP_ENDPOINT = os.environ.get("MCP_ENDPOINT", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None
SPACE_HOST = os.environ.get("SPACE_HOST", "").strip()
FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

MEDIA_DIR = Path(__file__).resolve().parent / "public_media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

status_log = []
files_cache = []

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    status_log.append(line)
    del status_log[:-50]

def register_file(path: Path):
    files_cache.append(path)
    while len(files_cache) > 15:
        old = files_cache.pop(0)
        old.unlink(missing_ok=True)

def get_public_host(request: Request = None) -> str:
    if request is not None:
        h = request.headers.get("x-forwarded-host") or request.headers.get("host")
        if h:
            return h.strip("/")
    return (SPACE_HOST or "huggingface.co").replace("https://", "").strip("/")

def call_gradio_space(space_id: str, prompt: str):
    client = Client(space_id, token=HF_TOKEN)
    api_info = client.view_api(return_format="dict", print_info=False)
    endpoints = api_info.get("named_endpoints", {})
    target_api = None
    for ep_name, meta in endpoints.items():
        params = meta.get("parameters", [])
        if any("prompt" in str(p.get("parameter_name", "")).lower() or "text" in str(p.get("parameter_name", "")).lower() for p in params):
            target_api = ep_name
            break
    if not target_api and endpoints:
        target_api = next(iter(endpoints.keys()))
    if not target_api:
        raise RuntimeError(f"No callable endpoint found on {space_id}")

    meta = endpoints[target_api]
    kwargs = {}
    for p in meta.get("parameters", []):
        pname = p.get("parameter_name")
        if not pname:
            continue
        low = pname.lower()
        if "prompt" in low or "text" in low or "caption" in low:
            kwargs[pname] = prompt
        elif not p.get("parameter_has_default", False):
            ptype = str(p.get("python_type", {}).get("type", ""))
            if "int" in ptype:
                kwargs[pname] = 0
            elif "float" in ptype:
                kwargs[pname] = 1.0
            elif "bool" in ptype:
                kwargs[pname] = False
            else:
                kwargs[pname] = prompt
    return client.predict(**kwargs, api_name=target_api)

def extract_file_path(res) -> str:
    if isinstance(res, str) and os.path.exists(res):
        return res
    if isinstance(res, dict):
        for k in ("video", "image", "audio", "url", "path"):
            v = res.get(k)
            if isinstance(v, str) and os.path.exists(v):
                return v
            if isinstance(v, dict) and isinstance(v.get("path"), str):
                return v["path"]
    if isinstance(res, (list, tuple)):
        for item in res:
            found = extract_file_path(item)
            if found:
                return found
    raise RuntimeError(f"Could not extract output file from Space response: {res}")

def generate_480x320_image(prompt: str, host: str = None):
    log(f"Generating Image (MiniMax-H3-Image): {prompt}")
    res = call_gradio_space("MiniMaxAI/minimax-h3-image", prompt)
    img_file = extract_file_path(res)
    img = Image.open(img_file).resize((480, 320), Image.Resampling.LANCZOS).convert("RGB")
    out_path = MEDIA_DIR / f"{uuid.uuid4().hex}.jpg"
    img.save(out_path, format="JPEG", quality=90)
    register_file(out_path)
    h = host or get_public_host()
    return f"https://{h}/img/{out_path.name}", str(out_path)

def generate_ai_video_bundle(prompt: str, host: str = None):
    log(f"Generating Video (Wan 2.2 14B): {prompt}")
    res = call_gradio_space("Upsampler/wan-2-2-14b-text-to-video", prompt)
    mp4_path = extract_file_path(res)

    cap = cv2.VideoCapture(str(mp4_path))
    raw_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if not raw_frames:
        raise RuntimeError("No frames decoded from Wan 2.2 video.")

    indices = np.linspace(0, len(raw_frames) - 1, min(14, len(raw_frames)), dtype=int)
    sampled = [raw_frames[i].resize((480, 320), Image.Resampling.LANCZOS).convert("RGB") for i in indices]

    frames_jpg = []
    for pil_img in sampled:
        tmp_f = MEDIA_DIR / f"_tmp_{uuid.uuid4().hex}.jpg"
        pil_img.save(tmp_f, format="JPEG", quality=85)
        frames_jpg.append(tmp_f.read_bytes())
        tmp_f.unlink(missing_ok=True)

    out_vid = MEDIA_DIR / f"{uuid.uuid4().hex}.vid"
    with out_vid.open("wb") as f:
        f.write(struct.pack("<I", len(frames_jpg)))
        for jb in frames_jpg:
            f.write(struct.pack("<I", len(jb)))
            f.write(jb)

    gif_path = MEDIA_DIR / f"{uuid.uuid4().hex}.gif"
    sampled[0].save(gif_path, save_all=True, append_images=sampled[1:], duration=120, loop=0)

    register_file(out_vid)
    register_file(gif_path)
    h = host or get_public_host()
    return f"https://{h}/vid/{out_vid.name}", str(gif_path)

def generate_ai_song_ogg(prompt: str, host: str = None):
    log(f"Composing Song (MiniMax Music 3): {prompt}")
    res = call_gradio_space("MiniMaxAI/MiniMax-Music3", prompt)
    audio_file = extract_file_path(res)

    out_ogg = MEDIA_DIR / f"{uuid.uuid4().hex}.ogg"
    cmd = [
        FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(audio_file), "-ac", "1", "-ar", "24000",
        "-c:a", "libopus", "-b:a", "64k", "-frame_duration", "60",
        "-f", "ogg", str(out_ogg)
    ]
    subprocess.run(cmd, check=True, timeout=90)
    register_file(out_ogg)
    h = host or get_public_host()
    return f"https://{h}/ogg/{out_ogg.name}", str(out_ogg)

def fetch_and_transcode(query: str, host: str = None):
    log(f"Searching SoundCloud: {query}")
    ydl_opts = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "ignoreerrors": True,
        "socket_timeout": 25,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"scsearch5:{query}", download=False)

    entries = (info or {}).get("entries") or []
    track = next((e for e in entries if e and e.get("url")), None)
    if not track:
        raise RuntimeError("No playable SoundCloud track found.")

    title = track.get("title") or query
    artist = track.get("uploader") or track.get("artist") or "Unknown"
    headers = track.get("http_headers") or {}
    out_path = MEDIA_DIR / f"{uuid.uuid4().hex}.ogg"

    cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y"]
    if headers:
        hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        cmd += ["-headers", hdr]
    cmd += [
        "-i", track["url"], "-vn", "-ac", "1", "-ar", "24000",
        "-c:a", "libopus", "-b:a", "48k", "-frame_duration", "60",
        "-t", "240", "-f", "ogg", str(out_path)
    ]

    log(f"Converting to OGG Opus: {title} — {artist}")
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=280)
    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size < 1024:
        out_path.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg conversion failed.")

    register_file(out_path)
    h = host or get_public_host()
    public_url = f"https://{h}/ogg/{out_path.name}"
    log(f"OGG ready: {title} ({out_path.stat().st_size} bytes)")
    return public_url, title, artist
async def handle_message(ws, data):
    method = data.get("method")
    msg_id = data.get("id")
    params = data.get("params") or {}

    if method == "initialize":
        await ws.send(json.dumps({
            "jsonrpc": "2.0", "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "xiaozhi-ai-studio", "version": "15.0.0"},
            }
        }))
    elif method == "ping":
        await ws.send(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {}}))
    elif method == "tools/list":
        await ws.send(json.dumps({
            "jsonrpc": "2.0", "id": msg_id,
            "result": {
                "tools": [
                    {
                        "name": "play_english_music",
                        "description": "Search SoundCloud and get a direct HTTPS OGG audio URL for existing songs.",
                        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                    },
                    {
                        "name": "generate_ai_song",
                        "description": "Compose a full AI song with vocals/music using MiniMax Music 3 and get an HTTPS OGG URL to play on the speaker.",
                        "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
                    },
                    {
                        "name": "generate_ai_image",
                        "description": "Generate a high-detail MiniMax-H3 AI image from a text prompt and get a direct HTTPS JPEG URL to show on the 4.0-inch screen.",
                        "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
                    },
                    {
                        "name": "generate_ai_video",
                        "description": "Generate a high-definition Wan 2.2 14B animated AI video loop from a text prompt and get a direct HTTPS video bundle URL to play on the 4.0-inch screen.",
                        "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
                    },
                ]
            }
        }))
    elif method == "tools/call":
        tool_name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if tool_name == "play_english_music":
                query = str(args.get("query") or "")
                url, title, artist = await asyncio.to_thread(fetch_and_transcode, query)
                reply = f"Found {title} by {artist}. Immediately call self.music.play_url with url: {url}"
            elif tool_name == "generate_ai_song":
                prompt = str(args.get("prompt") or "")
                url, _ = await asyncio.to_thread(generate_ai_song_ogg, prompt)
                reply = f"Composed AI song for '{prompt}'. Immediately call self.music.play_url with url: {url}"
            elif tool_name == "generate_ai_image":
                prompt = str(args.get("prompt") or "")
                url, _ = await asyncio.to_thread(generate_480x320_image, prompt)
                reply = f"Generated image for '{prompt}'. Immediately call self.display.show_image with url: {url}"
            elif tool_name == "generate_ai_video":
                prompt = str(args.get("prompt") or "")
                url, _ = await asyncio.to_thread(generate_ai_video_bundle, prompt)
                reply = f"Generated Wan 2.2 video loop for '{prompt}'. Immediately call self.display.play_video with url: {url}"
            else:
                raise RuntimeError(f"Unknown tool: {tool_name}")

            await ws.send(json.dumps({
                "jsonrpc": "2.0", "id": msg_id,
                "result": {"content": [{"type": "text", "text": reply}], "isError": False},
            }))
        except Exception as exc:
            log(f"TOOL ERROR ({tool_name}): {exc}")
            await ws.send(json.dumps({
                "jsonrpc": "2.0", "id": msg_id,
                "result": {"content": [{"type": "text", "text": f"Failed: {exc}"}], "isError": True},
            }))

async def mcp_loop():
    if not MCP_ENDPOINT:
        log("ERROR: MCP_ENDPOINT secret missing.")
        return
    while True:
        try:
            log("Connecting to XiaoZhi MCP...")
            async with websockets.connect(MCP_ENDPOINT, ping_interval=20, ping_timeout=30) as ws:
                log("CONNECTED to XiaoZhi MCP!")
                async for raw in ws:
                    await handle_message(ws, json.loads(raw))
        except Exception as exc:
            log(f"Reconnecting ({exc})...")
            await asyncio.sleep(5)

threading.Thread(target=lambda: asyncio.run(mcp_loop()), daemon=True).start()
with gr.Blocks(title="XiaoZhi AI Studio Pro (Wan 2.2 14B + MiniMax)") as demo:
    gr.Markdown("## XiaoZhi AI Studio Pro — Wan 2.2 14B Video + MiniMax Music 3 + MiniMax-H3-Image")
    with gr.Row():
        with gr.Column():
            img_prompt = gr.Textbox(label="1. MiniMax-H3 Image Prompt", value="cute cyberpunk robot cat in neon rain, 8k")
            img_btn = gr.Button("Test Image Gen", variant="primary")
            img_preview = gr.Image(label="Generated 480x320 Image")
            img_btn.click(fn=lambda p: generate_480x320_image(p)[1], inputs=img_prompt, outputs=img_preview)
        with gr.Column():
            vid_prompt = gr.Textbox(label="2. Wan 2.2 14B Video Prompt", value="a cute fluffy cat walking across a sunny wooden floor")
            vid_btn = gr.Button("Test Wan 2.2 Video", variant="primary")
            vid_preview = gr.Image(label="Generated Animation")
            vid_btn.click(fn=lambda p: generate_ai_video_bundle(p)[1], inputs=vid_prompt, outputs=vid_preview)
        with gr.Column():
            song_prompt = gr.Textbox(label="3. MiniMax Music 3 Prompt", value="upbeat pop song with catchy chorus and synth beat")
            song_btn = gr.Button("Test MiniMax Music 3", variant="primary")
            song_preview = gr.Audio(label="Generated Track")
            song_btn.click(fn=lambda p: generate_ai_song_ogg(p)[1], inputs=song_prompt, outputs=song_preview)

    log_box = gr.Textbox(value=lambda: "\n".join(status_log), lines=14, label="Live Server Log")
    gr.Button("Refresh Logs").click(fn=lambda: "\n".join(status_log), outputs=log_box)

demo.queue()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/ogg/{filename}")
def serve_ogg(filename: str):
    file_path = MEDIA_DIR / Path(filename).name
    if not file_path.exists():
        return Response(status_code=404)
    return FileResponse(path=str(file_path), media_type="audio/ogg")

@app.get("/img/{filename}")
def serve_img(filename: str):
    file_path = MEDIA_DIR / Path(filename).name
    if not file_path.exists():
        return Response(status_code=404)
    return FileResponse(path=str(file_path), media_type="image/jpeg")

@app.get("/gif/{filename}")
def serve_gif(filename: str):
    file_path = MEDIA_DIR / Path(filename).name
    if not file_path.exists():
        return Response(status_code=404)
    return FileResponse(path=str(file_path), media_type="image/gif")

@app.get("/vid/{filename}")
def serve_vid(filename: str):
    file_path = MEDIA_DIR / Path(filename).name
    if not file_path.exists():
        return Response(status_code=404)
    return FileResponse(path=str(file_path), media_type="application/octet-stream")

@app.post("/api/prompt")
async def api_prompt(request: Request):
    body = await request.json()
    prompt = str(body.get("prompt") or "").strip()
    low = prompt.lower()
    host = get_public_host(request)
    try:
        if any(k in low for k in ["video", "animate", "animation", "moving", "walking"]):
            clean_p = prompt
            for prefix in ["make a video of", "generate a video of", "create a video of", "video of"]:
                if low.startswith(prefix):
                    clean_p = prompt[len(prefix):].strip()
            vid_url, gif_path = await asyncio.to_thread(generate_ai_video_bundle, clean_p, host)
            gif_url = f"https://{host}/gif/{Path(gif_path).name}"
            return JSONResponse({"ok": True, "type": "video", "esp_url": vid_url, "pc_url": gif_url, "subtitle": f"Wan 2.2 Video: {clean_p}"})
        elif any(k in low for k in ["draw", "image", "picture", "photo", "art", "paint", "generate an image"]):
            clean_p = prompt
            for prefix in ["draw", "generate an image of", "create an image of", "image of", "picture of"]:
                if low.startswith(prefix):
                    clean_p = prompt[len(prefix):].strip()
            img_url, _ = await asyncio.to_thread(generate_480x320_image, clean_p, host)
            return JSONResponse({"ok": True, "type": "image", "esp_url": img_url, "pc_url": img_url, "subtitle": f"MiniMax Art: {clean_p}"})
        elif any(k in low for k in ["compose", "beat", "instrumental", "generate a song", "make a song", "minimax"]):
            clean_p = prompt
            for prefix in ["compose a", "compose", "generate a song about", "make a song about", "make a beat"]:
                if low.startswith(prefix):
                    clean_p = prompt[len(prefix):].strip()
            ogg_url, _ = await asyncio.to_thread(generate_ai_song_ogg, clean_p, host)
            return JSONResponse({"ok": True, "type": "audio", "esp_url": ogg_url, "pc_url": ogg_url, "subtitle": f"MiniMax Song: {clean_p}"})
        else:
            query = prompt
            for prefix in ["play ", "song ", "music "]:
                if low.startswith(prefix):
                    query = prompt[len(prefix):].strip()
            ogg_url, title, artist = await asyncio.to_thread(fetch_and_transcode, query, host)
            return JSONResponse({"ok": True, "type": "audio", "esp_url": ogg_url, "pc_url": ogg_url, "subtitle": f"Playing: {title} — {artist}"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

app = gr.mount_gradio_app(app, demo, path="/", ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
