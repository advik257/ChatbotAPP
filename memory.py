from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg_pool import ConnectionPool
from config import Config

_pool = None

def get_pool():
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            conninfo=Config.POSTGRES_URI,
            max_size=20,
            kwargs={"autocommit": True, "prepare_threshold": 0}
        )
    return _pool

def get_checkpointer():
    """Short-Term Memory: Saves chat history per thread_id"""
    pool = get_pool()
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    return checkpointer

def get_store():
    """Long-Term Memory: Saves user facts across sessions"""
    pool = get_pool()
    store = PostgresStore(pool)
    store.setup()
    return store

def save_user_memory(store, user_id: str, key: str, value: str):
    """Save fact with history - never overwrites old value"""
    namespace = ("users", user_id, "facts")
    existing = store.get(namespace, key)
    if existing:
        old_data = existing.value
        old_current = old_data.get("value")
        history = old_data.get("history", [])
        if old_current and old_current != value and old_current not in history:
            history.append(old_current)
        if value not in history:
            history.append(value)
    else:
        history = [value]
    store.put(
        namespace,
        key,
        {"value": value, "history": history, "user_id": user_id}
    )
    print(f"[Long-Term Memory] Saved {key}: {value} | History: {history}")

def get_user_memories(store, user_id: str) -> str:
    try:
        items = store.search(("users", user_id, "facts"))
        if not items:
            return "No long-term memories yet."
        lines = []
        for item in items:
            current = item.value.get("value")
            history = item.value.get("history", [])
            if len(history) > 1:
                prev = ", ".join([h for h in history if h != current])
                lines.append(f"{item.key}: {current} (previous: {prev})")
            else:
                lines.append(f"{item.key}: {current}")
        return "\n".join(lines)
    except Exception:
        return "No long-term memories yet."