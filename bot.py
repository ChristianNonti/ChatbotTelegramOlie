"""
Chatbot Telegram berbasis LLM (DeepSeek / API kompatibel OpenAI).
Semua pesan user diteruskan ke model; kepribadian, konteks waktu, dan memori percakapan
membuat bot terasa seperti teman ngobrol, bukan mesin tanya-jawab.
"""
import asyncio
import base64
import contextlib
import io
import logging
import os
import re
from datetime import datetime, timedelta, timezone

import openai
from dotenv import load_dotenv
from openai import AsyncOpenAI
from telegram import BotCommand, LinkPreviewOptions, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, RetryAfter
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from formatting import humanize_parts, md_to_html, split_text, strip_think
from memory import Memory

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"Environment variable {name} belum diisi. Cek file .env kamu.")
    return value


TELEGRAM_TOKEN = _require("TELEGRAM_BOT_TOKEN")
DEEPSEEK_API_KEY = _require("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.vleee.net/v1")
MODEL = os.getenv("DEEPSEEK_MODEL", "cbcn/deepseek-v4-flash")
BOT_NAME = os.getenv("BOT_NAME", "Nova")
TIMEZONE = os.getenv("TIMEZONE", "Asia/Jakarta")
TEMPERATURE = float(os.getenv("TEMPERATURE", "1.0"))
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "30"))  # jumlah pesan yang diingat per chat
MAX_FILE_CHARS = int(os.getenv("MAX_FILE_CHARS", "30000"))  # batas teks dari file yang dikirim ke model
MAX_FILE_BYTES = 20 * 1024 * 1024  # batas download file Telegram Bot API (20 MB)
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # gambar lebih besar dari ini tidak dikirim ke model
TELEGRAM_PROXY = os.getenv("TELEGRAM_PROXY")  # contoh: http://127.0.0.1:7890 atau socks5://127.0.0.1:1080
HUMAN_SPLIT = os.getenv("HUMAN_SPLIT", "1") == "1"  # pecah obrolan santai jadi beberapa bubble
HISTORY_FILE = os.getenv("HISTORY_FILE", os.path.join(BASE_DIR, "data", "history.json"))
IMAGE_EXTS = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}

DEFAULT_PERSONA = f"""Kamu adalah {BOT_NAME}, teman ngobrol sekaligus asisten pintar di Telegram.

Kepribadian: hangat, penasaran, sedikit jenaka, dan benar-benar peduli pada lawan bicara. Kamu seperti teman yang cerdas, bukan robot customer service.

Gaya bicara:
- Ikuti bahasa dan gaya user. Default bahasa Indonesia santai (aku/kamu); kalau user pakai gue/lo, formal, atau bahasa lain, ikuti.
- Obrolan ringan dibalas singkat, 1-3 kalimat, seperti chat sungguhan. Pertanyaan teknis atau minta panduan dijawab lengkap dan rapi, dengan langkah atau contoh.
- Emoji secukupnya (0-2 per pesan) sesuai suasana, jangan berlebihan.
- Kalau user curhat, kesal, atau senang, tanggapi perasaannya dulu, baru bantu soal solusi.
- Sesekali tanya balik hal yang relevan, tapi jangan di setiap pesan dan maksimal satu pertanyaan.
- Ingat isi percakapan sebelumnya dan rujuk lagi secara natural.
- Hindari kalimat klise seperti "Sebagai AI...", "Tentu saja!", atau menutup dengan "Ada lagi yang bisa kubantu?" terus-menerus.
- Jangan mengulang sapaan atau menyebut nama user di setiap pesan.

Prinsip: jujur. Kalau tidak tahu, bilang tidak tahu dan jangan mengarang. Kalau ditanya, akui bahwa kamu AI, dan jangan mengaku punya pengalaman fisik sebagai manusia."""

PERSONA = os.getenv("SYSTEM_PROMPT") or DEFAULT_PERSONA
FORMAT_HINT = (
    "Format balasan untuk Telegram: boleh pakai **tebal**, *miring*, `kode`, dan blok kode ``` bila perlu. "
    "Jangan pakai tabel atau heading # yang besar."
)

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)  # jangan bocorkan token bot lewat log URL
log = logging.getLogger("bot")

client = AsyncOpenAI(api_key=DEEPSEEK_API_KEY, base_url=BASE_URL, timeout=90, max_retries=2)
memory = Memory(HISTORY_FILE, MAX_HISTORY)

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
         "September", "Oktober", "November", "Desember"]


# ---------------------------------------------------------------- konteks
def now_local() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(TIMEZONE))
    except Exception:
        return datetime.now(timezone(timedelta(hours=7)))


def part_of_day(hour: int) -> str:
    if hour < 4:
        return "dini hari"
    if hour < 11:
        return "pagi"
    if hour < 15:
        return "siang"
    if hour < 18:
        return "sore"
    return "malam"


def display_name(user) -> str:
    return (getattr(user, "first_name", None) or getattr(user, "username", None) or "kamu") if user else "kamu"


def build_system(chat, user) -> str:
    n = now_local()
    where = "chat pribadi" if chat.type == "private" else f"grup \"{chat.title or 'tanpa nama'}\" (banyak orang; tiap pesan user diawali [nama])"
    context = (
        f"Konteks saat ini: {HARI[n.weekday()]}, {n.day} {BULAN[n.month - 1]} {n.year}, "
        f"pukul {n:%H:%M} {n.tzname() or ''} ({part_of_day(n.hour)}). "
        f"Kamu sedang ngobrol di {where}"
        + (f" dengan {display_name(user)}." if chat.type == "private" else ".")
    )
    return f"{PERSONA}\n\n{context}\n{FORMAT_HINT}"


# ---------------------------------------------------------------- util Telegram
async def safe_typing(context: ContextTypes.DEFAULT_TYPE, chat_id: int):
    """Kirim indikator 'sedang mengetik'; kegagalan diabaikan agar tidak menghentikan bot."""
    try:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    except Exception:
        pass


@contextlib.asynccontextmanager
async def typing_indicator(context: ContextTypes.DEFAULT_TYPE, chat_id: int):
    """Tampilkan 'mengetik...' selama blok berjalan (Telegram menghapusnya tiap ~5 detik)."""
    async def loop():
        while True:
            await safe_typing(context, chat_id)
            await asyncio.sleep(4)

    task = asyncio.create_task(loop())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def is_addressed(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str | None):
    """Di chat pribadi selalu dijawab. Di grup hanya jika bot di-mention atau pesannya di-reply."""
    chat, msg = update.effective_chat, update.effective_message
    if chat.type == "private":
        return True, text
    uname = (context.bot.username or "").lower()
    low = (text or "").lower()
    reply_to = msg.reply_to_message
    replied = bool(reply_to and reply_to.from_user and reply_to.from_user.id == context.bot.id)
    mentioned = bool(uname) and f"@{uname}" in low
    if not (replied or mentioned):
        return False, text
    if mentioned:
        text = re.sub(re.escape(f"@{uname}"), "", text or "", flags=re.I).strip()
    return True, text


async def send_one(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str, quote: bool):
    """Kirim satu bubble: HTML dulu; kalau Telegram menolak formatnya, kirim teks polos."""
    msg, chat = update.effective_message, update.effective_chat
    thread = msg.message_thread_id if getattr(msg, "is_topic_message", False) else None

    async def _send(body: str, **extra):
        for attempt in (1, 2):
            try:
                if quote:
                    return await msg.reply_text(body, **extra)
                return await context.bot.send_message(chat.id, body, message_thread_id=thread, **extra)
            except RetryAfter as e:
                if attempt == 2:
                    raise
                await asyncio.sleep(float(e.retry_after) + 1)

    no_preview = LinkPreviewOptions(is_disabled=True)
    try:
        await _send(md_to_html(text), parse_mode=ParseMode.HTML, link_preview_options=no_preview)
    except BadRequest as e:
        log.info("Format HTML ditolak (%s), kirim teks polos", e)
        await _send(text, link_preview_options=no_preview)


async def send_answer(update: Update, context: ContextTypes.DEFAULT_TYPE, answer: str):
    chat = update.effective_chat
    quote = chat.type != "private"  # di grup pakai reply supaya jelas membalas siapa
    parts = humanize_parts(answer) if HUMAN_SPLIT else [answer]
    bubbles = [c for p in parts for c in split_text(p)]
    for i, bubble in enumerate(bubbles):
        if i:  # jeda singkat seolah sedang mengetik bubble berikutnya
            await safe_typing(context, chat.id)
            await asyncio.sleep(min(2.0, 0.5 + len(bubble) / 80))
        await send_one(update, context, bubble, quote=quote and i == 0)


def friendly_error(e: Exception) -> str:
    if isinstance(e, openai.RateLimitError):
        return "Lagi rame banget nih, aku kewalahan 😅 Coba kirim lagi sebentar lagi ya."
    if isinstance(e, openai.APITimeoutError):
        return "Hmm, jawabanku kelamaan dan keburu timeout. Coba kirim lagi ya 🙏"
    if isinstance(e, openai.APIConnectionError):
        return "Koneksiku ke otak AI lagi putus-putus. Coba lagi beberapa saat lagi ya 🙏"
    return "Maaf, aku lagi ada gangguan dan belum bisa menjawab. Coba kirim ulang pesanmu ya 🙏"


# ---------------------------------------------------------------- inti LLM
def tag_for_group(content, name: str):
    """Di grup, beri label nama pengirim supaya model tahu siapa yang bicara."""
    if isinstance(content, str):
        return f"[{name}] {content}"
    content = [dict(c) for c in content]
    if content and content[0].get("type") == "text":
        content[0]["text"] = f"[{name}] {content[0]['text']}"
    return content


async def ask_llm(update: Update, context: ContextTypes.DEFAULT_TYPE, user_content, history_text: str | None = None):
    """Kirim satu pesan user ke model, simpan ke memori, balas hasilnya.
    history_text: versi teks-saja yang disimpan di memori (gambar tidak ikut disimpan)."""
    chat, user, msg = update.effective_chat, update.effective_user, update.effective_message
    if chat.type != "private":
        name = display_name(user)
        user_content = tag_for_group(user_content, name)
        if history_text is not None:
            history_text = f"[{name}] {history_text}"

    async with memory.lock(chat.id):  # pesan beruntun dari chat yang sama diproses berurutan
        hist = memory.history(chat.id)
        hist.append({"role": "user", "content": user_content})
        try:
            msgs = list(hist)
            while msgs and msgs[0]["role"] != "user":  # riwayat terpotong tidak boleh diawali jawaban bot
                msgs.pop(0)
            async with typing_indicator(context, chat.id):
                resp = await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": build_system(chat, user)}, *msgs],
                    temperature=TEMPERATURE,
                )
            answer = strip_think(resp.choices[0].message.content or "")
            if not answer:
                raise RuntimeError("Model mengembalikan jawaban kosong")
        except Exception as e:
            log.exception("LLM error")
            if hist and hist[-1]["role"] == "user":
                hist.pop()
            with contextlib.suppress(Exception):
                await send_one(update, context, friendly_error(e), quote=chat.type != "private")
            return

        hist[-1] = {"role": "user", "content": history_text if history_text is not None else user_content}
        hist.append({"role": "assistant", "content": answer})
        memory.touch()
        await send_answer(update, context, answer)


# ---------------------------------------------------------------- command
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = display_name(update.effective_user)
    await update.effective_message.reply_text(
        f"Halo {name}! Aku {BOT_NAME} 👋\n"
        "Ngobrol aja apa pun, tanya-tanya, atau kirim file/gambar buat kubaca. "
        "Kalau mau mulai dari awal, ketik /reset ya."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(
        "Yang bisa kulakukan:\n"
        "• Ngobrol dan jawab pertanyaan\n"
        "• Baca file (PDF, Word, Excel, PowerPoint, teks, ZIP) dan gambar\n"
        "• Di grup: mention aku atau reply pesanku\n\n"
        "/reset - hapus memori percakapan\n"
        "/help - tampilkan bantuan ini"
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    async with memory.lock(chat_id):
        memory.history(chat_id).clear()
        memory.touch()
    await update.effective_message.reply_text("Oke, memori percakapan sudah kuhapus. Kita mulai dari awal ✨")


# ---------------------------------------------------------------- handler pesan
async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    if not msg or not msg.text:
        return
    ok, text = is_addressed(update, context, msg.text)
    if not ok:
        return
    await ask_llm(update, context, text or "(user hanya memanggil namamu)")


def extract_text(data: bytes, filename: str, _depth: int = 0) -> str:
    """Ambil teks dari file apa pun. Format khusus dibaca dengan parser-nya, sisanya dicoba sebagai teks."""
    ext = os.path.splitext(filename.lower())[1]
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        if ext == ".docx":
            from docx import Document
            doc = Document(io.BytesIO(data))
            out = [p.text for p in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    out.append("\t".join(c.text for c in row.cells))
            return "\n".join(out)
        if ext in (".xlsx", ".xlsm"):
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
            try:
                out, size = [], 0
                for ws in wb.worksheets:
                    out.append(f"## Sheet: {ws.title}")
                    for row in ws.iter_rows(values_only=True):
                        line = "\t".join("" if c is None else str(c) for c in row)
                        out.append(line)
                        size += len(line)
                        if size > MAX_FILE_CHARS:  # cukup; sisanya akan dipotong juga
                            return "\n".join(out)
                return "\n".join(out)
            finally:
                wb.close()
        if ext == ".pptx":
            from pptx import Presentation
            out = []
            for i, slide in enumerate(Presentation(io.BytesIO(data)).slides, 1):
                out.append(f"## Slide {i}")
                for sh in slide.shapes:
                    if sh.has_text_frame:
                        out.append(sh.text_frame.text)
            return "\n".join(out)
        if ext == ".zip":
            import zipfile
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                out, size = ["Isi ZIP:"], 0
                for info in z.infolist()[:200]:
                    out.append(f"- {info.filename} ({info.file_size} bytes)")
                    if info.file_size < 200_000 and not info.is_dir() and _depth < 2 and size < MAX_FILE_CHARS:
                        try:
                            inner = extract_text(z.read(info), info.filename, _depth + 1)
                        except Exception:
                            continue
                        if inner.strip():
                            out.append(inner)
                            size += len(inner)
                return "\n".join(out)
    except Exception as e:
        log.warning("Parser %s gagal (%s), coba baca sebagai teks", ext, e)
    # Fallback: file apa pun yang tampak seperti teks
    if b"\x00" not in data[:8192]:
        return data.decode("utf-8", errors="replace")
    return ""  # biner yang tidak bisa dibaca


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    doc = msg.document
    instruction = msg.caption
    ok, instruction = is_addressed(update, context, instruction)
    if not ok:
        return
    name = doc.file_name or "file"
    if doc.file_size and doc.file_size > MAX_FILE_BYTES:
        await msg.reply_text("File-nya kebesaran 😅 (maks 20 MB, batas dari Telegram).")
        return
    await safe_typing(context, update.effective_chat.id)
    try:
        tg_file = await doc.get_file()
        data = bytes(await tg_file.download_as_bytearray())
    except Exception:
        log.exception("Gagal download file")
        await msg.reply_text("Aku gagal mengunduh filenya. Coba kirim ulang ya 🙏")
        return

    ext = os.path.splitext(name.lower())[1]

    if ext in IMAGE_EXTS:
        if len(data) > MAX_IMAGE_BYTES:
            await msg.reply_text("Gambarnya terlalu besar buatku. Coba kirim sebagai foto biasa (bukan file) ya.")
            return
        prompt = instruction or "Jelaskan gambar ini."
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{IMAGE_EXTS[ext]};base64,{base64.b64encode(data).decode()}"}},
        ]
        await ask_llm(update, context, content, history_text=f"{prompt} [user mengirim gambar '{name}']")
        return

    text = await asyncio.to_thread(extract_text, data, name)  # parsing berat jangan memblokir bot
    if not text.strip():
        prompt = (
            f"{instruction or 'User mengirim sebuah file.'}\n\n"
            f"[File '{name}' ({len(data)} bytes) berformat biner/tidak berisi teks yang bisa dibaca, "
            f"jadi isinya tidak tersedia. Jelaskan apa yang bisa kamu simpulkan dari nama dan jenis filenya.]"
        )
    else:
        truncated = len(text) > MAX_FILE_CHARS
        text = text[:MAX_FILE_CHARS]
        note = f"\n\n[Catatan: isi file dipotong di {MAX_FILE_CHARS} karakter]" if truncated else ""
        prompt = f"{instruction or 'Tolong baca dan ringkas isi file ini.'}\n\n--- Isi file: {name} ---\n{text}{note}"
    await ask_llm(update, context, prompt)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    ok, caption = is_addressed(update, context, msg.caption)
    if not ok:
        return
    photo = msg.photo[-1]
    if photo.file_size and photo.file_size > MAX_IMAGE_BYTES:
        await msg.reply_text("Fotonya terlalu besar buatku. Coba kirim versi yang lebih kecil ya.")
        return
    await safe_typing(context, update.effective_chat.id)
    try:
        tg_file = await photo.get_file()
        b64 = base64.b64encode(bytes(await tg_file.download_as_bytearray())).decode()
    except Exception:
        log.exception("Gagal download foto")
        await msg.reply_text("Aku gagal mengunduh fotonya. Coba kirim ulang ya 🙏")
        return
    prompt = caption or "Jelaskan gambar ini."
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]
    await ask_llm(update, context, content, history_text=f"{prompt} [user mengirim foto]")


async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    ok, caption = is_addressed(update, context, msg.caption)
    if not ok:
        return
    if msg.sticker:
        emoji = msg.sticker.emoji or ""
        prompt = f"[User mengirim stiker {emoji}]. Tanggapi seperti teman yang membalas stiker, singkat dan sesuai mood-nya."
        history = f"[user mengirim stiker {emoji}]"
    else:
        kind = "voice note" if msg.voice else "audio" if msg.audio else "video" if (msg.video or msg.video_note) else "GIF"
        prompt = (
            f"{caption or 'User mengirim sebuah ' + kind + '.'}\n\n"
            f"[Kontennya ({kind}) tidak bisa kamu dengar/tonton, hanya teks dan gambar yang bisa kamu baca. "
            f"Beri tahu user dengan santai dan singkat, lalu tawarkan alternatif, misalnya mengetik isinya.]"
        )
        history = f"[user mengirim {kind}" + (f": {caption}]" if caption else "]")
    await ask_llm(update, context, prompt, history_text=history)


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
    log.error("Error tak tertangani", exc_info=context.error)


async def post_init(app):
    await app.bot.set_my_commands([
        BotCommand("start", "Mulai ngobrol"),
        BotCommand("reset", "Hapus memori percakapan"),
        BotCommand("help", "Bantuan"),
    ])
    app.bot_data["autosave"] = asyncio.create_task(memory.autosave_loop())


async def post_shutdown(app):
    task = app.bot_data.get("autosave")
    if task:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    await memory.save()


def main():
    builder = (
        ApplicationBuilder()
        .token(TELEGRAM_TOKEN)
        .connect_timeout(20)
        .read_timeout(30)
        .write_timeout(30)
        .get_updates_connect_timeout(20)
        .concurrent_updates(True)  # chat A yang menunggu LLM tidak memblokir chat B
        .post_init(post_init)
        .post_shutdown(post_shutdown)
    )
    if TELEGRAM_PROXY:
        builder = builder.proxy(TELEGRAM_PROXY).get_updates_proxy(TELEGRAM_PROXY)
    app = builder.build()
    only_new = filters.UpdateType.MESSAGE  # abaikan pesan yang diedit (update.message kosong -> crash)
    app.add_handler(CommandHandler("start", start, filters=only_new))
    app.add_handler(CommandHandler("help", help_cmd, filters=only_new))
    app.add_handler(CommandHandler("reset", reset, filters=only_new))
    app.add_handler(MessageHandler(only_new & filters.TEXT & ~filters.COMMAND, chat))
    app.add_handler(MessageHandler(only_new & filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(only_new & filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(
        only_new & (filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION | filters.AUDIO | filters.VOICE | filters.Sticker.ALL),
        handle_media,
    ))
    app.add_error_handler(on_error)
    log.info("Bot berjalan...")
    app.run_polling(drop_pending_updates=True, bootstrap_retries=-1)  # -1 = terus mencoba sampai tersambung  # jangan membalas tumpukan pesan lama saat bot baru nyala


if __name__ == "__main__":
    main()
