import os
import asyncio

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes
)

from groq import Groq

from memory import (
    load_histories,
    get_history,
    update_history,
    clear_history
)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "Bạn là trợ lý AI thân thiện, thông minh. "
    "Giao tiếp tự nhiên bằng tiếng Việt. "
    "Hãy ghi nhớ ngữ cảnh hội thoại và trả lời chính xác."
)

client = Groq(api_key=GROQ_API_KEY)

# Nạp bộ nhớ từ Railway Volume
user_histories = load_histories()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Xin chào! Mình là trợ lý AI của bạn.\n"
        "Mình có thể ghi nhớ lịch sử trò chuyện.\n\n"
        "/clear - Xóa bộ nhớ hội thoại\n"
        "/help - Hướng dẫn sử dụng"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "HƯỚNG DẪN BOT AI\n\n"
        "Nhắn tin bình thường để trò chuyện.\n"
        "/clear - Xóa lịch sử trò chuyện.\n"
        "/help - Xem hướng dẫn."
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    clear_history(user_histories, user_id)

    await update.message.reply_text(
        "Đã xóa bộ nhớ hội thoại của bạn."
    )


async def ask_ai(messages):
    def request():
        return client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
        )

    return await asyncio.to_thread(request)


async def handle_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    user_id = update.effective_user.id
    user_message = update.message.text

    try:
        history = get_history(user_histories, user_id)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": user_message}
        ]

        response = await ask_ai(messages)

        bot_reply = response.choices[0].message.content

        if not bot_reply:
            raise ValueError("AI không trả về nội dung.")

        update_history(
            user_histories,
            user_id,
            "user",
            user_message
        )

        update_history(
            user_histories,
            user_id,
            "assistant",
            bot_reply
        )

        await update.message.reply_text(bot_reply)

    except Exception as e:
        print(f"Bot error: {e}")

        await update.message.reply_text(
            "Xin lỗi, hiện tại mình gặp sự cố. "
        "Bạn thử lại sau nhé!"
        )


def main():
    if not TELEGRAM_TOKEN or not GROQ_API_KEY:
        raise RuntimeError(
            "Thiếu TELEGRAM_TOKEN hoặc GROQ_API_KEY."
        )

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear))

    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_message
        )
    )

    print("Bot AI đang chạy...")

    app.run_polling()


if __name__ == "__main__":
    main()
