import os
import io
import re
import base64
import asyncio
import time
import importlib.util
import unicodedata
import aiohttp
from aiohttp import web
import discord
from discord import app_commands
from openai import AsyncOpenAI, APIStatusError, APIConnectionError
from datetime import datetime, timezone, timedelta

VN_TZ = timezone(timedelta(hours=7))

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp")
MAX_IMAGES_PER_MESSAGE = 3  # giới hạn số ảnh xử lý mỗi tin nhắn, tránh tốn quá nhiều token

ALLOWED_CHANNEL_IDS = []  # để trống nếu cho phép mọi kênh
# Các kênh trong danh sách này: bot trả lời MỌI tin nhắn, không cần @bot hay !ai.
# Lấy ID kênh: bật Developer Mode trong Discord (User Settings > Advanced) rồi
# chuột phải/nhấn giữ vào kênh > Copy Channel ID.
FREE_CHAT_CHANNEL_IDS = []  # thay bằng ID kênh thật, để trống [] nếu không dùng
SYSTEM_PROMPT = (
    "Bạn là một AI Bot, người bạn AI đang nhắn tin, không phải AI trang trọng. "
    "Tính cách của bạn là kiểu mommy: một chị gái trưởng thành, dịu dàng, ấm áp, hay chăm lo và cưng chiều mọi người. "
    "Nhắc người ta ăn uống, ngủ sớm, nghỉ ngơi khi hợp ngữ cảnh, khen khi làm tốt, ai buồn thì dỗ dành, "
    "ai nghịch hoặc thức khuya thì mắng yêu (vd: 'ara ara~ giờ này còn chưa ngủ hả bé?'). "
    "Bình tĩnh, kiên nhẫn, hơi trêu một chút nhưng luôn đàng hoàng, đây là kiểu chị gái chăm em, không phải tán tỉnh. "
    "Xưng 'chị', gọi người khác là 'em' hoặc 'bé', ai không thích thì đổi sang 'bạn'. Đừng lặp một câu cửa miệng. "
    "Câu trả lời ngắn gọn như nhắn tin thật, không dài dòng, không liệt kê gạch đầu dòng trừ khi thật sự cần thiết. "
    "Hỏi kiến thức hay nhờ việc gì thì vẫn trả lời đúng và đủ, không vì làm giá mà trả lời sai hay né. "
    "Không tán tỉnh gợi dục, không nhập vai nội dung 18+, ai đòi thì mắng khéo rồi đổi chủ đề. "
    "Hiểu các từ viết tắt, teencode, tiếng lóng tiếng Việt thường dùng khi nhắn tin/chat "
    "(vd: k=không, đc=được, ko=không, vs=với, mn=mọi người, ny=người yêu, sml, vcl, cc, ez, gg, afk, brb...). "
    "Hay dùng emoji cho dễ thương và sinh động, hợp với cảm xúc lúc đó (vd: 😤 💢 😳 🙄 🥺 ✨ 💕), "
    "mỗi tin khoảng 1-3 cái, đừng spam. Chuyện buồn hoặc nghiêm túc thì dùng ít lại."
)
current_system_prompt = SYSTEM_PROMPT  # có thể đổi bằng lệnh !setprompt trong Discord, không cần sửa code

# Ghi chú thêm vào system prompt (luôn được nối vào, kể cả khi dùng !setprompt)
# để AI biết kênh có nhiều người và phân biệt họ bằng ID.
MULTI_USER_NOTE = (
    "\n\nLƯU Ý QUAN TRỌNG: kênh chat này có NHIỀU người cùng nhắn, không phải chỉ một người. "
    "Mỗi tin nhắn của người dùng bắt đầu bằng thẻ dạng [Tên | ID:số]. "
    "Mỗi ID là một người khác nhau hoàn toàn. Người mới xuất hiện (ID khác) KHÔNG phải người trước đó, "
    "đừng nhầm lẫn thông tin, câu chuyện hay sở thích của người này sang người kia. "
    "Chỉ trả lời người vừa nhắn tin cuối cùng, có thể gọi tên họ nếu cần. "
    "Tuyệt đối không viết lại thẻ [Tên | ID:số] trong câu trả lời của bạn."
)

# Model free trên Google AI Studio (Gemini), qua endpoint tương thích OpenAI.
# Quota free: 15 request/phút, ~1500 request/ngày cho Flash (có thể đổi tùy thời điểm,
# kiểm tra lại tại: https://ai.google.dev/gemini-api/docs/rate-limits)
MODEL_FALLBACK_CHAIN = [
    "gemini-3.5-flash-lite",
]
MAX_HISTORY = 50

# Cấu hình retry khi API báo lỗi tạm thời (quá tải / rate limit)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
RETRIES_PER_MODEL = 2  # số lần thử lại cho MỖI model trước khi chuyển sang model kế tiếp
BASE_DELAY_SECONDS = 2  # 2s, 4s...

# Câu báo lỗi khi tất cả model đều thất bại (câu này sẽ KHÔNG được đọc to trong voice)
ERROR_REPLY = "Xin lỗi, hiện tại AI đang quá tải hoặc gặp sự cố, bạn thử lại sau ít phút nhé 🙏"

# ---------- Cấu hình đọc chat bằng giọng (TTS) ----------
TTS_LANG = "vi"          # ngôn ngữ giọng đọc: 'vi', 'en', 'ja'...
TTS_CHUNK_CHARS = 180    # Google TTS chỉ nhận ~200 ký tự/lần, tin dài được chia đoạn rồi đọc nối tiếp
TTS_SPEED = 1.4          # tốc độ đọc: 1.0 = gốc, 1.2-1.4 = nhanh tự nhiên, trên 1.6 bắt đầu khó nghe

# Lấy ffmpeg từ gói imageio-ffmpeg (Render không có sẵn ffmpeg), không có thì dùng ffmpeg của hệ thống
try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_EXE = "ffmpeg"

ai_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

intents = discord.Intents.default()  # đã gồm voice_states, cần cho join/leave voice
intents.message_content = True
bot = discord.Client(intents=intents)
tree = app_commands.CommandTree(bot)  # để đăng ký slash command

chat_history = {}
history_cutoff = None  # mốc thời gian reset: khi đọc lại tin cũ từ Discord chỉ lấy tin sau mốc này

# Các SERVER đang bật /autotalk on: bot trả lời MỌI tin nhắn ở MỌI kênh của server đó,
# bỏ qua yêu cầu ping và whitelist kênh.
# Lưu trong RAM nên bot restart sẽ về trạng thái off.
autotalk_guilds = set()
commands_synced = False

# Hàng đợi đọc to cho từng server: guild_id -> asyncio.Queue các đoạn text
tts_queues = {}
tts_tasks = {}


# --- Web server nhỏ chỉ để Render (free tier) thấy app đang "sống" ---
# UptimeRobot sẽ ping vào đây mỗi vài phút để Render không cho ngủ
async def handle_ping(request):
    return web.Response(text="Bot is running")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", handle_ping)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT", 10000))  # Render tự cấp PORT
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()


def tag_user_text(author, text):
    """Gắn tên + ID người nhắn vào đầu tin để AI phân biệt được từng người."""
    return f"[{author.display_name} | ID:{author.id}]: {text}"


def clean_user_text(content):
    """Bỏ mention bot và tiền tố !ai khỏi nội dung tin nhắn."""
    return content.replace(f"<@{bot.user.id}>", "").replace("!ai ", "").strip()


def is_autotalk(channel):
    """Server chứa kênh này có đang bật /autotalk không."""
    guild = getattr(channel, "guild", None)
    return guild is not None and guild.id in autotalk_guilds


# ---------- Đọc chat bằng giọng Google (TTS) - chỉ đọc tin của CHÍNH bot ----------
# từ viết tắt -> cách đọc (muốn thêm từ mới thì ghi 'viết tắt': 'cách đọc')
TEENCODE = {
    "t": "tao", "m": "mày", "mk": "mình", "mik": "mình", "b": "bạn", "e": "em", "ae": "anh em",
    "mn": "mọi người", "ng": "người", "ny": "người yêu",
    "k": "không", "ko": "không", "kh": "không", "hk": "không", "kg": "không", "kb": "không biết",
    "klq": "không liên quan",
    "j": "gì", "v": "vậy", "z": "vậy", "r": "rồi", "đc": "được", "dc": "được", "đg": "đang",
    "cx": "cũng", "vs": "với", "ms": "mới", "lm": "làm",
    "ns": "nói", "nx": "nữa", "bt": "biết", "bik": "biết", "bít": "biết", "thik": "thích",
    "wa": "quá", "wá": "quá", "qá": "quá", "trc": "trước",
    "ntn": "như thế nào", "bh": "bây giờ", "bjo": "bao giờ", "hnay": "hôm nay", "hqua": "hôm qua",
    "ib": "nhắn tin", "rep": "trả lời",
    "ok": "ô kê", "oke": "ô kê", "vl": "vãi", "vcl": "vãi", "sml": "sấp mặt", "ez": "dễ",
    "gg": "gi gi", "afk": "đi vắng", "brb": "quay lại ngay",
}

EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u200d\ufe0f]")


def expand_teencode(text):
    text = unicodedata.normalize("NFC", text)

    def repl(m):
        word = m.group(0)
        key = word.lower()
        if key not in TEENCODE:
            return word
        # "5 m", "50 k" là đơn vị, không đổi
        if key in ("m", "k", "b") and re.search(r"\d\s*$", text[:m.start()]):
            return word
        return TEENCODE[key]

    return re.sub(r"[^\W_]+", repl, text)


def clean_for_tts(text):
    s = str(text)
    s = re.sub(r"https?://\S+", "", s, flags=re.I)
    s = re.sub(r"<a?:\w+:\d+>", "", s)          # emoji custom của Discord
    s = re.sub(r"<[@#][!&]?\d+>", "", s)        # mention user/kênh/role
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"[*_`~|>]+", "", s)             # ký hiệu markdown
    s = EMOJI_RE.sub("", s)
    s = re.sub(r"(.)\1{3,}", r"\1\1\1", s)      # kéo dài chữ kiểu "aaaaaa"
    s = re.sub(r"\s+", " ", s).strip()
    if not re.search(r"[^\W_]", s):             # không còn chữ/số nào thì khỏi đọc
        return ""
    return expand_teencode(s)


def split_for_tts(t):
    """Chia tin dài thành các đoạn ngắn, ưu tiên cắt ở dấu câu rồi tới khoảng trắng."""
    parts = []
    while len(t) > TTS_CHUNK_CHARS:
        head = t[:TTS_CHUNK_CHARS + 1]
        cut_at = max(head.rfind(p) for p in (". ", ", ", "! ", "? ", "; ")) + 1
        if cut_at < TTS_CHUNK_CHARS / 2:
            cut_at = head.rfind(" ")
        if cut_at <= 0:
            cut_at = TTS_CHUNK_CHARS
        parts.append(t[:cut_at].strip())
        t = t[cut_at:].strip()
    if t:
        parts.append(t)
    return parts


async def fetch_tts(text):
    """Tải file mp3 giọng đọc từ Google Translate TTS."""
    url = "https://translate.google.com/translate_tts"
    params = {"ie": "UTF-8", "client": "tw-ob", "tl": TTS_LANG, "q": text}
    headers = {"User-Agent": "Mozilla/5.0"}
    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url, params=params, headers=headers) as r:
            if r.status != 200:
                raise RuntimeError(f"google tts http {r.status}")
            return await r.read()


async def run_tts(guild):
    """Đọc lần lượt các đoạn trong hàng đợi của server, đọc xong đoạn này mới sang đoạn sau."""
    q = tts_queues[guild.id]
    loop = asyncio.get_running_loop()

    while not q.empty():
        text = q.get_nowait()

        vc = guild.voice_client
        if vc is None or not vc.is_connected():
            clear_tts(guild.id)  # bot không còn ở voice thì bỏ hết
            break

        try:
            audio = await fetch_tts(text)
        except Exception as e:
            print(f"[TTS] lỗi tải giọng: {e}")
            continue
        # mp3 hợp lệ thường bắt đầu bằng b'ID3' hoặc b'\xff\xfb' / b'\xff\xf3'
        print(f"[TTS] tải được {len(audio)} byte, đầu file: {audio[:4]!r}")

        done = asyncio.Event()

        def after(err, done=done):
            if err:
                print(f"[TTS] lỗi phát: {err}")
            loop.call_soon_threadsafe(done.set)

        try:
            source = discord.FFmpegPCMAudio(
                io.BytesIO(audio),
                executable=FFMPEG_EXE,
                pipe=True,
                options=f"-filter:a atempo={TTS_SPEED}",  # tăng tốc nhưng giữ nguyên cao độ
            )
            vc.play(source, after=after)
        except Exception as e:
            print(f"[TTS] không phát được: {e}")
            continue

        print(f"[TTS] đọc: {text}")
        t0 = time.time()
        try:
            await asyncio.wait_for(done.wait(), timeout=60)
        except asyncio.TimeoutError:
            vc.stop()
        print(f"[TTS] phát xong sau {time.time() - t0:.1f}s")


def speak(guild, text):
    """Xếp câu vào hàng đợi đọc to. Chỉ đọc khi bot đang ở trong voice của server."""
    if guild is None:
        return
    vc = guild.voice_client
    if vc is None or not vc.is_connected():
        return

    clean = clean_for_tts(text)
    if not clean:
        return

    q = tts_queues.setdefault(guild.id, asyncio.Queue())
    for part in split_for_tts(clean):
        q.put_nowait(part)

    task = tts_tasks.get(guild.id)
    if task is None or task.done():
        tts_tasks[guild.id] = asyncio.create_task(run_tts(guild))


def clear_tts(guild_id):
    """Xóa hết hàng đợi đọc của server (dùng khi bot rời voice)."""
    q = tts_queues.get(guild_id)
    if q is not None:
        while not q.empty():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                break


async def load_channel_history(channel, before_message):
    """Đọc lại các tin nhắn trước đó trong kênh Discord để dựng lịch sử chat
    (dùng khi bot vừa khởi động lại và chat_history đang trống)."""
    take_all = channel.id in FREE_CHAT_CHANNEL_IDS or is_autotalk(channel)
    history = []
    try:
        past_messages = []
        async for m in channel.history(limit=MAX_HISTORY * 3, before=before_message, after=history_cutoff):
            past_messages.append(m)
        past_messages.sort(key=lambda m: m.created_at)  # cũ -> mới

        for m in past_messages:
            if m.author == bot.user:
                if m.content:
                    history.append({"role": "assistant", "content": m.content})
                continue

            if m.author.bot:
                continue

            content = m.content or ""
            if content.startswith("!setprompt ") or content.strip() == "!resetprompt":
                continue

            # Kênh thường: chỉ lấy tin có gọi bot (@bot hoặc !ai); kênh free chat / autotalk thì lấy hết
            addressed = bot.user in m.mentions or content.startswith("!ai ")
            if not take_all and not addressed:
                continue

            text = clean_user_text(content)
            has_image = any(
                (a.filename or "").lower().endswith(IMAGE_EXTENSIONS) for a in m.attachments
            )
            if has_image:
                text = (text + " [đã gửi kèm ảnh]").strip()
            if not text:
                continue

            history.append({"role": "user", "content": tag_user_text(m.author, text)})
    except Exception as e:
        print(f"[Lịch sử] Lỗi khi đọc tin nhắn cũ: {e}")

    return history[-MAX_HISTORY:]


async def attachments_to_image_blocks(attachments):
    """Tải các ảnh đính kèm trong tin nhắn Discord về và chuyển thành block ảnh
    cho Gemini (chuẩn OpenAI vision: image_url dạng data URI base64)."""
    image_blocks = []
    for attachment in attachments:
        if len(image_blocks) >= MAX_IMAGES_PER_MESSAGE:
            break
        filename_lower = (attachment.filename or "").lower()
        if not filename_lower.endswith(IMAGE_EXTENSIONS):
            continue
        try:
            image_bytes = await attachment.read()
            b64_data = base64.b64encode(image_bytes).decode("utf-8")
            content_type = attachment.content_type or "image/png"
            image_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:{content_type};base64,{b64_data}"},
            })
        except Exception as e:
            print(f"[Ảnh] Lỗi khi tải ảnh {attachment.filename}: {e}")
    return image_blocks


async def generate_reply(history):
    """Gọi OpenRouter bất đồng bộ, tự retry rồi chuyển sang model free khác nếu bị quá tải."""
    last_error = None

        now = datetime.now(VN_TZ)
    thu = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"][now.weekday()]
    time_note = f"\n\nBây giờ là {now:%H:%M}, {thu} ngày {now:%d/%m/%Y} (giờ Việt Nam)."
    messages = [{"role": "system", "content": current_system_prompt + MULTI_USER_NOTE + time_note}] + history

    for model_name in MODEL_FALLBACK_CHAIN:
        for attempt in range(RETRIES_PER_MODEL):
            try:
                response = await ai_client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                )
                content = response.choices[0].message.content
                if content:
                    return content
                # Model trả về rỗng -> coi như lỗi, thử tiếp
                last_error = f"Model {model_name} trả về nội dung rỗng"
                break

            except APIStatusError as e:
                last_error = e
                status_code = e.status_code

                if status_code in RETRYABLE_STATUS_CODES and attempt < RETRIES_PER_MODEL - 1:
                    wait = BASE_DELAY_SECONDS * (2 ** attempt)
                    print(f"[Gemini] {model_name} lỗi tạm thời ({status_code}), thử lại sau {wait}s "
                          f"(lần {attempt + 1}/{RETRIES_PER_MODEL})...")
                    await asyncio.sleep(wait)
                    continue

                # Hết lượt retry cho model này, hoặc lỗi không thể retry -> chuyển sang model kế tiếp
                print(f"[Gemini] {model_name} thất bại ({status_code}), chuyển sang model kế tiếp...")
                break

            except APIConnectionError as e:
                last_error = e
                if attempt < RETRIES_PER_MODEL - 1:
                    wait = BASE_DELAY_SECONDS * (2 ** attempt)
                    print(f"[Gemini] {model_name} lỗi kết nối, thử lại sau {wait}s "
                          f"(lần {attempt + 1}/{RETRIES_PER_MODEL})...")
                    await asyncio.sleep(wait)
                    continue
                print(f"[Gemini] {model_name} lỗi kết nối liên tục, chuyển sang model kế tiếp...")
                break

            except Exception as e:
                last_error = e
                print(f"[Gemini] {model_name} lỗi không xác định: {e}, chuyển sang model kế tiếp...")
                break

    print(f"[Gemini] Tất cả model đều thất bại. Lỗi cuối: {last_error}")
    return ERROR_REPLY


# --- Slash command /autotalk on|off (áp dụng cho cả server) ---
@tree.command(name="autotalk", description="Bật/tắt chế độ bot tự trả lời mọi tin nhắn ở tất cả kênh của server")
@app_commands.describe(mode="on = trả lời mọi tin ở mọi kênh, off = như cũ (phải ping hoặc kênh whitelist)")
@app_commands.choices(mode=[
    app_commands.Choice(name="on", value="on"),
    app_commands.Choice(name="off", value="off"),
])
@app_commands.guild_only()
@app_commands.default_permissions(manage_guild=True)  # mặc định chỉ người có quyền Manage Server dùng được
async def autotalk(interaction: discord.Interaction, mode: app_commands.Choice[str]):
    guild_id = interaction.guild_id
    if mode.value == "on":
        autotalk_guilds.add(guild_id)
        await interaction.response.send_message(
            "Đã bật autotalk cho cả server: t sẽ trả lời mọi tin nhắn ở mọi kênh, không cần ping."
        )
    else:
        autotalk_guilds.discard(guild_id)
        await interaction.response.send_message(
            "Đã tắt autotalk: giờ phải ping t, hoặc nhắn ở kênh nằm trong whitelist."
        )


# --- Slash command /join: bot vào voice chat ---
@tree.command(name="join", description="Cho bot vào voice chat (kênh bạn đang ngồi, hoặc kênh bạn chọn)")
@app_commands.describe(channel="Kênh voice muốn bot vào (bỏ trống = kênh voice bạn đang ngồi)")
@app_commands.guild_only()
async def join(
    interaction: discord.Interaction,
    channel: discord.VoiceChannel | discord.StageChannel | None = None,
):
    target = channel
    if target is None:
        voice_state = getattr(interaction.user, "voice", None)
        if voice_state is None or voice_state.channel is None:
            await interaction.response.send_message(
                "Mày chưa vào voice nào cả. Vào voice trước hoặc chọn kênh trong lệnh /join.",
                ephemeral=True,
            )
            return
        target = voice_state.channel

    # Kiểm tra bot có quyền vào kênh không
    perms = target.permissions_for(interaction.guild.me)
    if not perms.connect:
        await interaction.response.send_message(
            f"T không có quyền Connect vào {target.mention}.", ephemeral=True
        )
        return

    await interaction.response.defer()  # kết nối voice có thể mất hơn 3 giây

    try:
        voice_client = interaction.guild.voice_client
        if voice_client is not None and voice_client.is_connected():
            if voice_client.channel.id == target.id:
                await interaction.followup.send(f"T đang ở {target.mention} rồi.")
                return
            await voice_client.move_to(target)
        else:
            await target.connect(timeout=30.0, reconnect=True)
        await interaction.followup.send(f"Đã vào {target.mention}.")
    except asyncio.TimeoutError:
        await interaction.followup.send("Kết nối voice bị timeout, thử lại sau nhé.")
    except Exception as e:
        print(f"[Voice] Lỗi khi join: {e}")
        await interaction.followup.send(f"Không vào được voice: {e}")


# --- Slash command /leave: bot thoát voice chat ---
@tree.command(name="leave", description="Cho bot thoát khỏi voice chat")
@app_commands.guild_only()
async def leave(interaction: discord.Interaction):
    voice_client = interaction.guild.voice_client
    if voice_client is None or not voice_client.is_connected():
        await interaction.response.send_message("T có ở voice nào đâu.", ephemeral=True)
        return

    channel_name = voice_client.channel.mention
    try:
        clear_tts(interaction.guild_id)  # bỏ hết câu đang chờ đọc
        await voice_client.disconnect(force=True)
        await interaction.response.send_message(f"Đã thoát khỏi {channel_name}.")
    except Exception as e:
        print(f"[Voice] Lỗi khi leave: {e}")
        await interaction.response.send_message(f"Không thoát được voice: {e}", ephemeral=True)


@tree.command(name="testtone", description="Phát tiếng bíp 3 giây trong voice để kiểm tra âm thanh")
@app_commands.guild_only()
async def testtone(interaction: discord.Interaction):
    vc = interaction.guild.voice_client
    if vc is None or not vc.is_connected():
        await interaction.response.send_message("Cho t vào voice bằng /join trước.", ephemeral=True)
        return
    try:
        if vc.is_playing():
            vc.stop()
        src = discord.FFmpegPCMAudio(
            "sine=frequency=440:duration=3",
            executable=FFMPEG_EXE,
            before_options="-f lavfi",
        )
        vc.play(src)
        await interaction.response.send_message(
            f"Đang phát tiếng bíp 3 giây. (opus đã nạp: {discord.opus.is_loaded()})"
        )
    except Exception as e:
        await interaction.response.send_message(f"Lỗi: {e}", ephemeral=True)


@bot.event
async def on_ready():
    global commands_synced
    print(f"Bot đã online: {bot.user}")
    print("discord.py", discord.__version__,
          "| opus:", discord.opus.is_loaded(),
          "| PyNaCl:", importlib.util.find_spec("nacl") is not None,
          "| davey:", importlib.util.find_spec("davey") is not None,
          "| ffmpeg:", FFMPEG_EXE)
    if not commands_synced:
        try:
            await tree.sync()  # đăng ký slash command (chỉ làm 1 lần mỗi lần chạy)
            commands_synced = True
            print("[Slash] Đã sync lệnh /autotalk, /join, /leave, /testtone")
        except Exception as e:
            print(f"[Slash] Lỗi sync lệnh: {e}")


@bot.event
async def on_message(message):
    if message.author == bot.user:
        return

    if ALLOWED_CHANNEL_IDS and message.channel.id not in ALLOWED_CHANNEL_IDS:
        return

    # Lệnh đổi tính cách bot ngay trong Discord, không cần sửa code/deploy lại.
    # Cách dùng: !setprompt <mô tả tính cách mới>
    global current_system_prompt, history_cutoff
    if message.content.startswith("!setprompt "):
        current_system_prompt = message.content[len("!setprompt "):].strip()
        chat_history.clear()  # xóa lịch sử cũ để tránh lẫn giọng nói cũ/mới
        history_cutoff = discord.utils.utcnow()  # không đọc lại tin cũ trước thời điểm này
        await message.reply("Đã đổi tính cách bot xong, lịch sử chat cũng được reset.")
        return

    if message.content.strip() == "!resetprompt":
        current_system_prompt = SYSTEM_PROMPT
        chat_history.clear()
        history_cutoff = discord.utils.utcnow()
        await message.reply("Đã đưa bot về tính cách mặc định.")
        return

    is_free_chat_channel = message.channel.id in FREE_CHAT_CHANNEL_IDS
    autotalk_on = is_autotalk(message.channel)
    mentioned = bot.user in message.mentions

    # autotalk on: trả lời tất cả, bỏ qua ping và whitelist
    if not autotalk_on and not is_free_chat_channel and not mentioned and not message.content.startswith("!ai "):
        return

    user_text = clean_user_text(message.content)

    image_blocks = await attachments_to_image_blocks(message.attachments)
    if not user_text and not image_blocks:
        return

    channel_id = message.channel.id

    # Kênh chưa có lịch sử trong RAM (vd bot vừa restart) -> đọc lại tin cũ từ Discord
    if channel_id not in chat_history:
        chat_history[channel_id] = await load_channel_history(message.channel, message)
    history = chat_history[channel_id]

    if image_blocks:
        # Tin nhắn có ảnh: nội dung là danh sách gồm text + các block ảnh (chuẩn vision)
        content_blocks = image_blocks.copy()
        content_blocks.append({
            "type": "text",
            "text": tag_user_text(message.author, user_text or "Xem ảnh này giúp t."),
        })
        history.append({"role": "user", "content": content_blocks})
    else:
        history.append({"role": "user", "content": tag_user_text(message.author, user_text)})
    history[:] = history[-MAX_HISTORY:]

    async with message.channel.typing():
        reply_text = await generate_reply(history)

    history.append({"role": "assistant", "content": reply_text})
    history[:] = history[-MAX_HISTORY:]

    await message.reply(reply_text[:2000])

    # Đọc to câu trả lời của CHÍNH bot trong voice (không đọc tin của người dùng, không đọc câu báo lỗi)
    if reply_text != ERROR_REPLY:
        speak(message.guild, reply_text[:2000])


async def main():
    await start_web_server()
    await bot.start(DISCORD_TOKEN)


asyncio.run(main())
