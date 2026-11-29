"""Offline Study Buddy - Streamlit UI.  Run:  streamlit run app.py"""
import base64
from pathlib import Path

import streamlit as st

from ingest import BASE_DIR, BOOKS_DIR, ingest_pdf
from rag_engine import RagEngine, page_label

ASSETS_DIR = BASE_DIR / "assets"
BG_IMAGE_PATH = ASSETS_DIR / "study_bg.jpg"
BOOK_COVER_PATH = ASSETS_DIR / "book_cover.jpg"

st.set_page_config(
    page_title="Offline Study Buddy",
    page_icon=":material/menu_book:",
    layout="centered",
)

SAMPLE_QUESTIONS = [
    "Was the Non-Cooperation Movement started in 1922?",
    "Why did Gandhiji withdraw the Non-Cooperation Movement?",
    "What was the Rowlatt Act?",
]


@st.cache_data(show_spinner=False)
def _bg_data_uri(path_str: str) -> str:
    data = Path(path_str).read_bytes()
    return base64.b64encode(data).decode("ascii")


def apply_sky_glass_style():
    bg_rule = "background-color: #BAE6FD;"
    if BG_IMAGE_PATH.exists():
        b64 = _bg_data_uri(str(BG_IMAGE_PATH))
        bg_rule = (
            f"background-color: #BAE6FD;"
            f"background-image: linear-gradient(135deg, rgba(186, 230, 253, 0.34) 0%, "
            f"rgba(224, 242, 254, 0.28) 55%, rgba(125, 211, 252, 0.38) 100%), "
            f"url('data:image/jpeg;base64,{b64}');"
            "background-size: contain;"
            "background-repeat: no-repeat;"
            "background-position: center center;"
            "background-attachment: fixed;"
        )

    st.html(
        f"""<style>
        .stApp {{
            {bg_rule}
        }}
        [data-testid="stHeader"] {{
            background: linear-gradient(90deg, #0369A1 0%, #0284C7 55%, #0EA5E9 100%);
            border-bottom: 1px solid #075985;
            box-shadow: 0 2px 10px rgba(3, 105, 161, 0.22);
        }}
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        [data-testid="stMainBlockContainer"] {{
            background: rgba(255, 255, 255, 0.88);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(125, 211, 252, 0.90);
            border-radius: 20px;
            box-shadow: 0 12px 36px rgba(3, 105, 161, 0.14);
            padding: 2rem 2.2rem 2.5rem 2.2rem;
            margin-top: 1rem;
            margin-bottom: 1.5rem;
        }}
        [data-testid="stSidebar"] > div:first-child {{
            background: linear-gradient(180deg, #BAE6FD 0%, #E0F2FE 48%, #F0F9FF 100%);
            border-right: 1px solid #7DD3FC;
        }}
        .st-key-sample_box {{
            background: rgba(186, 230, 253, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.75);
            border-radius: 14px;
            box-shadow: none;
        }}
        [data-testid="stChatMessage"] {{
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(125, 211, 252, 0.80);
            border-radius: 14px;
            padding: 0.85rem 1.05rem;
            box-shadow: 0 4px 14px rgba(3, 105, 161, 0.08);
        }}
        [data-testid="stBottom"] > div {{
            background: transparent;
        }}
        [data-testid="stChatInput"] > div {{
            background: #FFFFFF !important;
            border: 2px solid #0284C7 !important;
            border-radius: 14px !important;
            box-shadow: 0 6px 20px rgba(3, 105, 161, 0.22) !important;
        }}
        [data-testid="stChatInput"] textarea {{
            background: #FFFFFF !important;
            color: #0F172A !important;
        }}
        h1 {{
            color: #075985;
            letter-spacing: -0.02em;
        }}
        .stButton > button {{
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        .stButton > button:hover:not(:disabled) {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(3, 105, 161, 0.22);
        }}
        </style>"""
    )


apply_sky_glass_style()


@st.cache_resource(show_spinner="Loading Study Buddy…")
def load_engine():
    return RagEngine()


def show_images(images):
    if not images:
        return
    if len(images) == 1:
        img = images[0]
        st.image(str(BASE_DIR / img["path"]), caption=img["caption"], alt=img["caption"], width=420)
    else:
        cols = st.columns(len(images))
        for col, img in zip(cols, images):
            with col:
                st.image(
                    str(BASE_DIR / img["path"]),
                    caption=img["caption"],
                    alt=img["caption"],
                    width="stretch",
                )


def show_sources(chunks):
    with st.expander(f"Sources ({len(chunks)} textbook passages)", icon=":material/format_quote:"):
        for i, c in enumerate(chunks, 1):
            st.markdown(f"**[S{i}] {c['chapter']}** — {page_label(c)}")
            st.caption(c["source_file"])
            st.markdown("> " + c["text"].replace("\n", "\n> "))


engine = load_engine()
BOOKS_DIR.mkdir(exist_ok=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header(":material/menu_book: My textbooks")
    model_options = engine.list_models()
    selected_model = st.selectbox(
        "AI model",
        model_options,
        index=0,
        key="selected_model",
    )
    ok, msg = engine.check_ollama(selected_model)
    if ok:
        st.badge(msg, icon=":material/check_circle:", color="green")
    else:
        st.error(msg, icon=":material/error:")

    uploads = st.file_uploader("Add textbook PDF(s)", type="pdf", accept_multiple_files=True)
    for up in uploads or []:
        dest = BOOKS_DIR / Path(up.name).name
        if not dest.exists():
            dest.write_bytes(up.getbuffer())
            st.toast(f"Saved {dest.name}", icon=":material/check:")

    pdfs = sorted(p.name for p in BOOKS_DIR.glob("*.pdf"))
    indexed = engine.indexed_books()
    if not pdfs:
        st.caption(f"Drop PDFs into `{BOOKS_DIR.name}/` or upload them above.")
    else:
        with st.container(border=True):
            for p in pdfs:
                icon = ":material/check_circle:" if p in indexed else ":material/schedule:"
                st.markdown(f"{icon} `{p}`")

    to_index = st.multiselect("PDFs to index", pdfs, default=[p for p in pdfs if p not in indexed])
    if st.button(
        "Build or update index",
        icon=":material/build:",
        disabled=not to_index,
        width="stretch",
    ):
        bar = st.progress(0.0, text="Starting…")
        for n, name in enumerate(to_index):
            try:
                ingest_pdf(
                    BOOKS_DIR / name,
                    progress=lambda f, m, n=n, name=name: bar.progress(
                        min((n + f) / len(to_index), 1.0), text=f"{name}: {m}"
                    ),
                )
            except Exception as e:
                st.error(f"{name}: {e}")
        engine.refresh()
        st.rerun()

    scope = st.multiselect("Study from", indexed, default=indexed)
    if st.button("Clear chat", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------------- chat
st.title(":material/auto_stories: Offline study buddy")
st.caption("Ask a question or check what you remember — answers come only from your textbook, with exact chapter and page citations.")

if not st.session_state.messages:
    with st.container(border=True, key="sample_box"):
        st.markdown("**Try a question** to get started, or type your own below.")
        picked_sample = st.pills(
            "Sample questions",
            SAMPLE_QUESTIONS,
            label_visibility="collapsed",
            key="sample_question_pills",
        )
else:
    picked_sample = None

for m in st.session_state.messages:
    avatar = ":material/person:" if m["role"] == "user" else ":material/smart_toy:"
    with st.chat_message(m["role"], avatar=avatar):
        st.markdown(m["content"])
        if m.get("images"):
            show_images(m["images"])
        if m.get("sources"):
            show_sources(m["sources"])

typed_q = st.chat_input(
    "Ask a question or check a fact (e.g. Was the Non-Cooperation Movement started in 1922?)",
    submit_mode="disable",
)
q = typed_q or picked_sample

if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(q)
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        if not indexed:
            reply = "Please add a textbook PDF and click **Build or update index** in the sidebar first."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        elif not scope:
            reply = "Pick at least one textbook under **Study from** in the sidebar."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            with st.status(":shimmer[Looking through your textbook…]", type="compact") as status:
                chunks = engine.retrieve(q, scope)
                status.update(label=f"Found {len(chunks)} relevant passages", state="complete")
            answer = st.write_stream(engine.stream_answer(q, chunks, model=selected_model))
            images = engine.relevant_images(answer, chunks)
            if images:
                show_images(images)
            cites = engine.citations(answer, chunks)
            footer = (
                "\n\n**Find it in your book:**\n" + "\n".join(f"- {c}" for c in cites)
                if cites
                else ""
            )
            if footer:
                st.markdown(footer)
            if chunks:
                show_sources(chunks)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer + footer,
                    "images": images,
                    "sources": chunks,
                }
            )
