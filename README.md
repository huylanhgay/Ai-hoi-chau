# Ai-hoi-chau# app.py - One D Sub / Trung Việt Studio
import asyncio, os, re, shutil, subprocess, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).parent
JOBS = BASE / "jobs"; JOBS.mkdir(exist_ok=True)
MAX_BYTES = 2 * 1024 ** 3
BUDGET_S = int(os.getenv("BUDGET_MIN", "15")) * 60          # ngân sách thời gian mục tiêu
ALLOWED_EXT = {"mp4", "mov", "mkv", "webm", "avi"}
ALLOWED_DOMAINS = ("bilibili.com", "b23.tv", "douyin.com", "iesdouyin.com", "kuaishou.com", "xiaohongshu.com",
                   "xhslink.com", "weibo.com", "ixigua.com", "tiktok.com", "youtube.com", "youtu.be")
VOICES = {"vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"}

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 16 * 1024 * 1024
jobs, pool = {}, ThreadPoolExecutor(max_workers=int(os.getenv("WORKERS", "2")))

class Cancelled(Exception): pass

# ---------- phần cứng và chọn model theo ngân sách ----------
def _gpu():
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False
GPU, CPUS = _gpu(), os.cpu_count() or 4
# Tốc độ ước lượng (giây âm thanh xử lý được mỗi giây), CHƯA đo trên máy của bạn
RTF_GPU = {"large-v3": 8, "medium": 15, "small": 30, "base": 50, "tiny": 80}
RTF_CPU = {"large-v3": 0.3, "medium": 0.8, "small": 2.5, "base": 5, "tiny": 9}
ORDER = ["large-v3", "medium", "small", "base", "tiny"]
def rtf(m): return RTF_GPU[m] if GPU else RTF_CPU[m] * CPUS / 8

def pick_model(mode, dur):
    if mode == "quality": return "large-v3"
    if mode == "balanced": return "medium"
    top = "small" if mode == "fast" else "medium"            # auto: tối đa medium
    for m in ORDER[ORDER.index(top):]:
        if dur / rtf(m) <= BUDGET_S * 0.45:                  # nhận dạng chiếm tối đa ~45% ngân sách
            return m
    return "tiny"

_models, _mlock = {}, threading.Lock()
def get_model(name):
    from faster_whisper import WhisperModel
    with _mlock:
        if name not in _models:
            _models[name] = WhisperModel(name, device="cuda" if GPU else "cpu",
                                         compute_type="float16" if GPU else "int8", cpu_threads=0 if GPU else CPUS)
        return _models[name]

# ---------- tiện ích ----------
def is_allowed(url):
    p = urlparse(url); h = (p.hostname or "").lower()
    return p.scheme in ("http", "https") and any(h == d or h.endswith("." + d) for d in ALLOWED_DOMAINS)

def prog(job, step, pct, msg=""):
    if job["cancel"]: raise Cancelled()
    el = time.time() - job["t0"]
    job.update(step=step, progress=pct, message=msg, eta=int(el * (100 - pct) / pct) if pct >= 10 else 0)

def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)

def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip())

def ts(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def write_srt(path, segs, texts):
    with open(path, "w", encoding="utf-8") as f:
        for i, (s, t) in enumerate(zip(segs, texts), 1):
            f.write(f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n{t}\n\n")

def parse_glossary(txt):
    pairs = []
    for line in txt.splitlines():
        m = re.split(r"\s*[=＝]\s*", line.strip())
        if len(m) == 2 and m[0] and m[1]: pairs.append((m[0], m[1]))
    return sorted(pairs, key=lambda p: -len(p[0]))

# ---------- các bước ----------
def fetch_video(job):
    import yt_dlp
    h = 1080 if job["mode"] in ("balanced", "quality") else 720
    def hook(d):
        if d["status"] == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if tot: prog(job, "fetch", 2 + int(8 * d["downloaded_bytes"] / tot), "Đang tải video từ link...")
    opts = {"outtmpl": str(job["dir"] / "source.%(ext)s"), "noplaylist": True, "quiet": True,
            "format": f"bv*[height<={h}]+ba/b[height<={h}]/b", "merge_output_format": "mp4",
            "max_filesize": MAX_BYTES, "concurrent_fragment_downloads": 8, "socket_timeout": 20,
            "progress_hooks": [hook]}
    if os.getenv("COOKIES_FILE"): opts["cookiefile"] = os.getenv("COOKIES_FILE")
    with yt_dlp.YoutubeDL(opts) as ydl:
        return Path(ydl.extract_info(job["url"], download=True)["requested_downloads"][0]["filepath"])

def transcribe(job, wav, dur):
    mode = job["mode"]; name = pick_model(mode, dur)
    lang = {"zh": "zh", "yue": "yue", "auto": None}[job["source_lang"]]
    if lang == "yue" and name != "large-v3": lang = "zh"
    beam = {"quality": 5, "balanced": 3}.get(mode, 1)
    prog(job, "transcribe", 10, f"Nhận dạng giọng nói (model {name}, video {int(dur // 60)} phút)...")
    segments, _ = get_model(name).transcribe(str(wav), language=lang, beam_size=beam, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500}, condition_on_previous_text=False,
        initial_prompt="以下是普通话的句子。" if lang == "zh" else None)
    out = []
    for s in segments:
        if s.text.strip(): out.append({"start": s.start, "end": s.end, "text": s.text.strip()})
        prog(job, "transcribe", 10 + int(35 * min(s.end / dur, 1)), f"Nhận dạng giọng nói (model {name})...")
    return out

def translate_all(job, texts, pairs):
    from deep_translator import GoogleTranslator
    masked = []
    for t in texts:
        for i, (src, _) in enumerate(pairs): t = t.replace(src, f" QQ{i}QQ ")
        masked.append(t)
    out, idx = list(masked), [i for i, t in enumerate(masked) if t.strip()]
    batches = [idx[i:i + 25] for i in range(0, len(idx), 25)]
    def work(b):
        tr = GoogleTranslator(source="zh-CN", target="vi")
        for k in range(3):
            try: return b, tr.translate_batch([masked[i] for i in b])
            except Exception: time.sleep(1 + k)
        return b, [masked[i] for i in b]
    with ThreadPoolExecutor(8) as ex:
        for n, (b, res) in enumerate(ex.map(work, batches), 1):
            for i, r in zip(b, res): out[i] = r or masked[i]
            prog(job, "translate", 45 + int(15 * n / max(len(batches), 1)), "Đang dịch sang tiếng Việt...")
    def unmask(t):
        t = re.sub(r"q\s*q\s*(\d+)\s*q\s*q", lambda m: pairs[int(m[1])][1] if int(m[1]) < len(pairs) else m[0], t, flags=re.I)
        return re.sub(r"\s{2,}", " ", t).strip()
    return [unmask(t) for t in out]

def est_rate(text, slot, speed):                 # tự tăng tốc đọc nếu câu dài hơn khoảng thời gian cho phép
    est = len(text) / 13.0 / (speed / 100)
    extra = min(50, int(max(0, est / max(slot, 0.3) - 1) * 100))
    return f"{max(-50, min(100, (speed - 100) + extra)):+d}%"

async def tts_all(job, items, voice, d):
    import edge_tts
    sem, done = asyncio.Semaphore(12), 0
    async def one(i, text, rate):
        nonlocal done
        p = d / f"c{i}.mp3"
        async with sem:
            if job["cancel"]: return i, None
            for k in range(3):
                try:
                    await edge_tts.Communicate(text, voice, rate=rate).save(str(p)); break
                except Exception: await asyncio.sleep(1 + k)
            else: return i, None
        done += 1
        job.update(step="dub", progress=60 + int(25 * done / len(items)), message="Đang tạo giọng lồng tiếng...")
        return i, p
    return dict(await asyncio.gather(*(one(*it) for it in items)))

def build_track(segs, clips, total_ms, out_wav):
    from pydub import AudioSegment
    SR = 24000
    dec = lambda p: AudioSegment.from_file(p).set_frame_rate(SR).set_channels(1).set_sample_width(2) if p else None
    with ThreadPoolExecutor(8) as ex: audio = list(ex.map(dec, clips))
    chunks, cur = [], 0
    for i, (s, seg) in enumerate(zip(segs, audio)):
        if seg is None: continue
        start = int(s["start"] * 1000)
        nxt = int(segs[i + 1]["start"] * 1000) if i + 1 < len(segs) else total_ms
        if start > cur: chunks.append(b"\0\0" * (SR * (start - cur) // 1000)); cur = start
        room = max(300, nxt - cur)
        if len(seg) > room: seg = seg[:room].fade_out(80)
        chunks.append(seg.raw_data); cur += len(seg)
    if total_ms > cur: chunks.append(b"\0\0" * (SR * (total_ms - cur) // 1000))
    AudioSegment(data=b"".join(chunks), sample_width=2, frame_rate=SR, channels=1).export(out_wav, format="wav")

def mux(d, src, burn):
    base = ["ffmpeg", "-y", "-i", src.name, "-i", "dub.wav", "-map", "0:v:0", "-map", "1:a:0"]
    tail = ["-c:a", "aac", "-b:a", "128k", "-shortest", "dub.mp4"]
    enc = (["-c:v", "h264_nvenc", "-preset", "p1"] if GPU else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"])
    if burn:
        run(base + ["-vf", "subtitles=vi.srt:force_style='FontSize=18,Outline=1'"] + enc + tail, cwd=d)
    else:
        try: run(base + ["-c:v", "copy"] + tail, cwd=d)       # không mã hóa lại hình: rất nhanh
        except subprocess.CalledProcessError: run(base + enc + tail, cwd=d)

# ---------- quy trình chính ----------
def pipeline(job):
    d, jid = job["dir"], job["id"]
    try:
        prog(job, "fetch" if job["url"] else "transcribe", 2, "Bắt đầu xử lý...")
        src = fetch_video(job) if job["url"] else job["src"]
        run(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(d / "audio.wav")])
        dur = probe(src)
        segs = transcribe(job, d / "audio.wav", dur)
        if not segs: raise RuntimeError("Không nhận dạng được lời nói trong video.")
        write_srt(d / "zh.srt", segs, [s["text"] for s in segs])
        job["files"]["srt_zh"] = f"/files/{jid}/zh.srt"

        vi = translate_all(job, [s["text"] for s in segs], parse_glossary(job["glossary"]))
        write_srt(d / "vi.srt", segs, vi)
        job["files"]["srt"] = f"/files/{jid}/vi.srt"          # trang hiện phụ đề ngay, không cần chờ video

        if job["output"] != "srt":
            prog(job, "dub", 60, "Đang tạo giọng lồng tiếng...")
            items = [(i, t, est_rate(t, s["end"] - s["start"], job["speed"]))
                     for i, (s, t) in enumerate(zip(segs, vi)) if t.strip()]
            got = asyncio.run(tts_all(job, items, job["voice"], d))
            prog(job, "export", 88, "Đang ghép giọng vào video...")
            build_track(segs, [got.get(i) for i in range(len(segs))], int(dur * 1000), d / "dub.wav")
            prog(job, "export", 93, "Đang xuất video...")
            mux(d, Path(src), job["output"] == "burn")
            job["files"]["video"] = f"/files/{jid}/dub.mp4"
        job.update(status="done", step="export", progress=100, message="Hoàn tất", eta=0)
    except Cancelled:
        job["status"] = "cancelled"; shutil.rmtree(d, ignore_errors=True)
    except subprocess.CalledProcessError as e:
        job.update(status="error", message="Lỗi ffmpeg: " + (e.stderr or b"").decode(errors="ignore")[-300:])
    except Exception as e:
        job.update(status="error", message=f"Lỗi: {e}")

# ---------- API ----------
def cleanup():
    for p in JOBS.iterdir():
        if time.time() - p.stat().st_mtime > 86400:
            shutil.rmtree(p, ignore_errors=True); jobs.pop(p.name, None)

@app.get("/")
def index(): return render_template("index.html")

@app.post("/api/jobs")
def create_job():
    f, form = request.files.get("video"), request.form
    url = form.get("url", "").strip()
    if url and not is_allowed(url): return jsonify(error="Link không thuộc nền tảng được hỗ trợ."), 400
    if not url:
        ext = (f.filename.rsplit(".", 1)[-1].lower() if f and "." in f.filename else "")
        if ext not in ALLOWED_EXT: return jsonify(error="Chưa nhận được video hợp lệ."), 400
    cleanup()
    jid = uuid.uuid4().hex; d = JOBS / jid; d.mkdir()
    src = None
    if not url: src = d / f"source.{ext}"; f.save(src)
    try: speed = max(80, min(130, int(form.get("speed", 100))))
    except ValueError: speed = 100
    mode = form.get("mode", "auto"); mode = mode if mode in ("auto", "fast", "balanced", "quality") else "auto"
    voice = form.get("voice"); voice = voice if voice in VOICES else "vi-VN-HoaiMyNeural"
    output = form.get("output"); output = output if output in ("dub", "srt", "burn") else "dub"
    lang = form.get("source_lang"); lang = lang if lang in ("zh", "yue", "auto") else "zh"
    job = {"id": jid, "dir": d, "src": src, "url": url, "mode": mode, "voice": voice, "speed": speed, "output": output,
           "source_lang": lang, "glossary": form.get("glossary", ""), "status": "running", "step": "transcribe",
           "progress": 0, "message": "Đang chờ đến lượt...", "eta": 0, "files": {}, "cancel": False, "t0": time.time()}
    jobs[jid] = job; pool.submit(pipeline, job)
    return jsonify(job_id=jid)

@app.get("/api/jobs/<jid>")
def job_status(jid):
    j = jobs.get(jid)
    if not j: abort(404)
    return jsonify({k: j[k] for k in ("status", "step", "progress", "message", "eta", "files")})

@app.delete("/api/jobs/<jid>")
def job_cancel(jid):
    if jid in jobs: jobs[jid]["cancel"] = True
    return jsonify(ok=True)

@app.get("/files/<jid>/<name>")
def files(jid, name):
    if not re.fullmatch(r"[0-9a-f]{32}", jid): abort(404)
    return send_from_directory(JOBS / jid, name, as_attachment=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
