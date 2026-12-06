"""
streamlit_app.py
واجهة الشات. بتكلّم الـ API (FastAPI) عن طريق HTTP، ومبتحمّلش أي موديل بنفسها.

التشغيل (من الفولدر الرئيسي، والـ API شغّال في terminal تاني):
    python -m streamlit run ui/streamlit_app.py
"""
import re
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="wide")

# اتجاه كل فقرة بيتحدد حسب لغتها (العربي يمين والإنجليزي شمال)
st.markdown(
    """
    <style>
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li { unicode-bidi: plaintext; text-align: start; }
    textarea { unicode-bidi: plaintext; }
    </style>
    """,
    unsafe_allow_html=True,
)


def safe(text: str) -> str:
    """علامة $ في Markdown بتتفسّر كمعادلة رياضية، فبنهرّبها."""
    return text.replace("$", "\\$")


def error_text(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except Exception:
        return resp.text


def cited_numbers(text: str) -> set[int]:
    return {
        int(n)
        for group in re.findall(r"\[([\d\s,،]+)\]", text)
        for n in re.findall(r"\d+", group)
    }


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(safe(msg["content"]))
        sources = msg.get("sources") or []
        if sources:
            cited = cited_numbers(msg["content"])
            with st.expander(f"المصادر ({len(sources)}) · المستشهد بها: {len(cited)}"):
                for s in sources:
                    mark = "✅" if s["n"] in cited else "▫️"
                    st.markdown(f"{mark} **[{s['n']}]** صفحة {s['pages']} · score {s['score']}")
                    st.caption(safe(s["snippet"]))
# ---------------- الشريط الجانبي ----------------
with st.sidebar:
    st.header("📄 الملفات")

    try:
        r = requests.get(f"{API_URL}/documents", timeout=10)
        r.raise_for_status()
        docs = r.json()
    except requests.RequestException:
        st.error("مش قادر أوصل للـ API. اتأكد إن السيرفر شغّال على " + API_URL)
        st.stop()

    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))

    uploaded = st.file_uploader("ارفع ملف PDF", type=["pdf"])
    if uploaded is not None and st.button("جهّز الملف", type="primary"):
        with st.spinner("بيقرا الملف ويجهّزه (ممكن ياخد من 10 لـ 30 ثانية)..."):
            try:
                resp = requests.post(
                    f"{API_URL}/documents",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=300,
                )
            except requests.RequestException as e:
                st.error(f"فشل الاتصال بالـ API: {e}")
            else:
                if resp.ok:
                    new_doc = resp.json()
                    st.session_state["selected_doc_id"] = new_doc["doc_id"]
                    st.session_state["flash"] = f"الملف جاهز: {new_doc['filename']}"
                    st.rerun()
                else:
                    st.error(error_text(resp))

    doc = None
    if docs:
        names = {d["doc_id"]: d["filename"] for d in docs}
        selected = st.selectbox(
            "اختار ملف تسأل عنه",
            options=list(names),
            format_func=lambda i: names[i],
            key="selected_doc_id",
        )
        doc = next(d for d in docs if d["doc_id"] == selected)
        st.caption(f"{doc['pages']} صفحة فيها نص · {doc['chunks']} Chunk")

    top_k = st.slider("عدد المقاطع اللي تتبعت للموديل", 1, 10, 5)

# ---------------- الشات ----------------
st.title("📄 Chat with PDF")

if doc is None:
    st.info("ارفع ملف PDF من الشريط الجانبي عشان تبدأ.")
    st.stop()

history = st.session_state.setdefault("history", {}).setdefault(doc["doc_id"], [])

for msg in history:
    render_message(msg)

question = st.chat_input("اسأل عن محتوى الملف...")
if question:
    user_msg = {"role": "user", "content": question}
    history.append(user_msg)
    render_message(user_msg)

    with st.spinner("بيدوّر في الملف ويجاوب..."):
        try:
            resp = requests.post(
                f"{API_URL}/ask",
                json={"doc_id": doc["doc_id"], "question": question, "top_k": top_k},
                timeout=300,
            )
        except requests.RequestException as e:
            reply = {"role": "assistant", "content": f"⚠️ فشل الاتصال بالـ API: {e}"}
        else:
            if resp.ok:
                data = resp.json()
                reply = {"role": "assistant", "content": data["answer"], "sources": data["sources"]}
            else:
                reply = {"role": "assistant", "content": f"⚠️ {error_text(resp)}"}

    history.append(reply)
    render_message(reply)