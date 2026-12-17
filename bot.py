import os
import json
import sqlite3
import logging

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes
)

from groq import AsyncGroq

# =========================
# CONFIG
# =========================

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL = "openai/gpt-oss-20b"
MAX_HISTORY = 20

DB_DIR = os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "/data")
DB_PATH = os.path.join(DB_DIR, "minbot.db")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if not TELEGRAM_TOKEN:
    raise ValueError("Missing TELEGRAM_TOKEN")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY")

client = AsyncGroq(api_key=GROQ_API_KEY)


# =========================
# DATABASE
# =========================

def init_database():

    os.makedirs(DB_DIR, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                user_id INTEGER PRIMARY KEY,
                history TEXT NOT NULL
            )
        """)

        conn.commit()


def load_history(user_id):

    with sqlite3.connect(DB_PATH) as conn:

        row = conn.execute(
            "SELECT history FROM conversations WHERE user_id = ?",
            (user_id,)
        ).fetchone()

        if row:
            return json.loads(row[0])

        return []


def save_history(user_id, history):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO conversations (user_id, history)
            VALUES (?, ?)
            ON CONFLICT(user_id)
            DO UPDATE SET history = excluded.history
        """, (
            user_id,
            json.dumps(history, ensure_ascii=False)
        ))

        conn.commit()


def delete_history(user_id):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            "DELETE FROM conversations WHERE user_id = ?",
            (user_id,)
        )

        conn.commit()


# =========================
# COMMANDS
# =========================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    await update.message.reply_text(
        "Xin chào! Mình là Minbot AI.\n\n"
        "Mình có bộ nhớ hội thoại dài hạn.\n"
        "Bạn có thể trò chuyện với mình bất cứ lúc nào.\n\n"
        "/clear - Xóa bộ nhớ\n"
        "/help - Hướng dẫn"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):

    await update.message.reply_text(
        "HƯỚNG DẪN MINBOT\n\n"
        "• Nhắn tin để trò chuyện với AI\n"
        "• /clear: Xóa bộ nhớ hội thoại\n"
        "• /help: Xem hướng dẫn\n\n"
        "Minbot lưu tối đa 10 lượt hỏi đáp gần nhất."
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):

    user_id = update.effective_user.id
    delete_history(user_id)

    await update.message.reply_text(
        "Đã xóa toàn bộ lịch sử hội thoại của bạn!"
    )


# =========================
# AI CHAT
# =========================

async def handle_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    user_id = update.effective_user.id
    user_message = update.message.text

    history = load_history(user_id)

    history.append({
        "role": "user",
        "content": user_message
    })

    history = history[-MAX_HISTORY:]

    save_history(user_id, history)

    try:

        response = await client.chat.completions.create(

            model=MODEL,

            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là Minbot, trợ lý AI thân thiện. "
                        "Luôn nói tiếng Việt tự nhiên. "
                        "Hãy sử dụng lịch sử hội thoại để "
                        "duy trì ngữ cảnh trò chuyện."
                    )
                },
                *history
            ],

            temperature=0.7,
            max_tokens=1024
        )

        reply = response.choices[0].message.content

        if not reply:
            reply = "Mình chưa tạo được câu trả lời."

        history.append({
            "role": "assistant",
            "content": reply
        })

        history = history[-MAX_HISTORY:]

        save_history(user_id, history)

        await update.message.reply_text(reply)

    except Exception:

        logger.exception("Groq API error")

        # Khôi phục lịch sử trước tin nhắn lỗi
        history = load_history(user_id)

        if history and history[-1]["role"] == "user":
            history.pop()

        save_history(user_id, history)

        await update.message.reply_text(
            "Minbot đang gặp lỗi kết nối AI. "
            "Bạn thử lại sau nhé."
        )


# =========================
# MAIN
# =========================

def main():

    init_database()

    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .build()
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear))

    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_message
        )
    )

    print("MINBOT AI WITH LONG-TERM STORAGE STARTED")

    app.run_polling()


if __name__ == "__main__":
    main()
