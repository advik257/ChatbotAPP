import streamlit as st
import psycopg
from config import Config
from auth import init_users_table, signup, login
from agent_prod import ProductionAgent

st.set_page_config(page_title="Prod Chatbot", page_icon="💬", layout="wide")
init_users_table()

# --- Session ---
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- LOGIN PAGE ---
if not st.session_state.user_id:
    st.title("💬 Production Chatbot - Login")
    tab1, tab2 = st.tabs(["Login", "Signup"])
    with tab1:
        u = st.text_input("Username", key="login_u")
        p = st.text_input("Password", type="password", key="login_p")
        if st.button("Login"):
            if login(u, p):
                st.session_state.user_id = u
                st.rerun()
            else:
                st.error("Wrong username/password. Try Signup first.")
    with tab2:
        u2 = st.text_input("Choose Username", key="signup_u")
        p2 = st.text_input("Choose Password", type="password", key="signup_p")
        if st.button("Create Account"):
            if signup(u2, p2):
                st.success("Account created! Go to Login tab.")
            else:
                st.error("Username already exists.")
    st.stop()

# --- MAIN APP (After Login) ---
user_id = st.session_state.user_id

@st.cache_resource
def load_agent():
    return ProductionAgent()
agent = load_agent()

# Helper: Get user's threads from Postgres checkpoints
def get_user_threads(user_id: str):
    try:
        conn = psycopg.connect(Config.POSTGRES_URI, autocommit=True)
        cur = conn.cursor()
        # Checkpoints table has thread_id, but we need to filter by user?
        # LangGraph stores thread_id only, we prefix thread with user_id to isolate
        # Our threads are stored as f"{user_id}__{thread_id}"
        cur.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id")
        rows = cur.fetchall()
        conn.close()
        # Filter only this user's threads
        threads = [r[0] for r in rows if r[0].startswith(f"{user_id}__")]
        # Strip prefix for display
        return [t.replace(f"{user_id}__", "") for t in threads]
    except Exception:
        return []

# --- Sidebar: Chat List ---
with st.sidebar:
    st.title(f"👋 {user_id}")
    st.caption("Prod Chatbot - Postgres Memory")
    if st.button("🚪 Logout"):
        st.session_state.user_id = None
        st.session_state.thread_id = None
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("💬 Your Chats")
    if st.button("➕ + New Chat", use_container_width=True):
        import uuid
        new_thread = f"chat_{uuid.uuid4().hex[:6]}"
        st.session_state.thread_id = new_thread
        st.session_state.messages = []
        st.rerun()

    # List existing chats
    threads = get_user_threads(user_id)
    for t in reversed(threads):
        if st.button(f"💬 {t}", key=f"thread_{t}", use_container_width=True):
            st.session_state.thread_id = t
            # Load history from Postgres checkpointer
            try:
                config = {"configurable": {"thread_id": f"{user_id}__{t}"}}
                state = agent.app.get_state(config)
                msgs = state.values.get("messages", [])
                # Convert to UI format
                ui_msgs = []
                for m in msgs:
                    role = "user" if m.type == "human" else "assistant"
                    # Skip tool messages
                    if m.type in ["human", "ai"] and getattr(m, "content", ""):
                        ui_msgs.append({"role": role, "content": m.content})
                st.session_state.messages = ui_msgs
            except Exception:
                st.session_state.messages = []
            st.rerun()

# --- Main Chat Window ---
if not st.session_state.thread_id:
    st.info("👈 Click **+ New Chat** to start, or select an existing chat.")
    st.stop()

current_thread = st.session_state.thread_id
# Real thread_id in Postgres = user_id__thread_id (to isolate users)
real_thread_id = f"{user_id}__{current_thread}"

st.header(f"Chat: {current_thread}")
st.caption(f"User: {user_id} | Thread: {current_thread} | Stored in Postgres Always | Agents: RAG + Web (DuckDuckGo) + Wikipedia")

# Display messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything... Try: What is RAG? / Who is 【entity-Elon Musk¦canonical_name=Elon Musk】? / Latest AI news?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking... (RAG / Web / 【entity-Wikipedia¦canonical_name=Wikipedia】 + Guardrails)"):
            answer = agent.chat(user_id=user_id, thread_id=real_thread_id, user_input=prompt)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()