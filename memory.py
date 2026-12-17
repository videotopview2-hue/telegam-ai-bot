import os
import json
import tempfile

DATA_DIR = "/data"
MEMORY_FILE = os.path.join(DATA_DIR, "memory.json")

MAX_HISTORY = 20


def load_histories():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(MEMORY_FILE):
        return {}

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_histories(histories):
    os.makedirs(DATA_DIR, exist_ok=True)

    fd, temp_file = tempfile.mkstemp(dir=DATA_DIR)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(histories, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_file, MEMORY_FILE)

    except Exception:
        if os.path.exists(temp_file):
            os.remove(temp_file)
        raise


def get_history(histories, user_id):
    return histories.get(str(user_id), [])


def update_history(histories, user_id, role, content):
    user_id = str(user_id)

    if user_id not in histories:
        histories[user_id] = []

    histories[user_id].append({
        "role": role,
        "content": content
    })

    histories[user_id] = histories[user_id][-MAX_HISTORY:]

    save_histories(histories)


def clear_history(histories, user_id):
    histories[str(user_id)] = []
    save_histories(histories)
