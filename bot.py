import os
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from groq import Groq

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama-3.3-70b-versatile"
MAX_HISTORY = 10

client = Groq(api_key=GROQ_API_KEY)
user_histories = {}

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Xin chào! Mình là bot AI của bạn.\n"
        "Cứ nhắn tin bình thường, mình sẽ trả lời.\n\n"
        "Lệnh:\n/clear - Xóa lịch sử chat\n/help - Xem hướng dẫn"
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Cách dùng:\n- Nhắn tin bình thường để chat với AI\n- /clear : Xóa bộ nhớ hội thoại\n- /help : Xem lại hướng dẫn"
    )

async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_histories[user_id] = []
    await update.message.reply_text("Đã xóa lịch sử chat.")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_message = update.message.text

    if user_id not in user_histories:
        user_histories[user_id] = []

    user_histories[user_id].append({"role": "user", "content": user_message})

    if len(user_histories[user_id]) > MAX_HISTORY * 2:
        user_histories[user_id] = user_histories[user_id][-MAX_HISTORY * 2:]

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Bạn là trợ lý AI thân thiện, nói chuyện tự nhiên bằng tiếng Việt."},
                *user_histories[user_id]
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        bot_reply = response.choices[0].message.content
        user_histories[user_id].append({"role": "assistant", "content": bot_reply})
        await update.message.reply_text(bot_reply)
    except Exception as e:
        await update.message.reply_text(f"Lỗi: {str(e)}")

def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot đang chạy...")
    app.run_polling()

if __name__ == "__main__":
    main()