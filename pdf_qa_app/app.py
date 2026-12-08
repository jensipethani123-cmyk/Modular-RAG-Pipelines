import csv
import difflib
import html
import json
import os
import re
from datetime import datetime
from io import BytesIO, StringIO
from groq import Groq
from pypdf import PdfReader

try:
    import pypdfium2 as pdfium
except Exception:
    pdfium = None

from rapidocr_onnxruntime import RapidOCR
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="KinetixRAG",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

for key, val in {
    "doc_chunks": [],
    "doc_pages": [],
    "ocr_pages_used": [],
    "loaded_file_name": "",
    "loaded_file_size_kb": 0,
    "loaded_file_ext": "PDF",
    "compare_file_name": "",
    "compare_chunks": [],
    "active_file_count": 0,
    "chat_history": [],
    "active_nav": "Dashboard",
    "selected_model": "llama-3.1-8b-instant",
    "top_k_chunks": 4,
    "pending_question": "",
    "upload_success_banner": False,
    "live_speech_parts": [],
    "pdf_audio_lang": "English",
    "pdf_audio_label": "",
    "active_spoken_turn": None,
    "active_spoken_nonce": "",
    "answer_speech_rate": 1.0,
    "mic_lang": "en-IN",
    "mic_transcript": "",
    "last_api_status": "",
    "scroll_to_latest": False,
    "bilingual_mode": False,
    "bilingual_lang": "Gujarati",
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

_OCR_ENGINE = None


def get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, .stApp {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background:
                radial-gradient(circle at 64% 12%, rgba(99, 102, 241, 0.34), transparent 34%),
                radial-gradient(circle at 86% 24%, rgba(56, 189, 248, 0.16), transparent 36%),
                radial-gradient(circle at 18% 82%, rgba(79, 70, 229, 0.20), transparent 40%),
                radial-gradient(1.2px 1.2px at 12% 18%, rgba(255,255,255,0.85), transparent),
                radial-gradient(1px 1px at 31% 11%, rgba(147,197,253,0.75), transparent),
                radial-gradient(1.3px 1.3px at 54% 28%, rgba(255,255,255,0.85), transparent),
                radial-gradient(1px 1px at 78% 14%, rgba(196,181,253,0.8), transparent),
                radial-gradient(1.2px 1.2px at 93% 42%, rgba(255,255,255,0.75), transparent),
                radial-gradient(1px 1px at 43% 76%, rgba(125,211,252,0.6), transparent),
                linear-gradient(135deg, #020512 0%, #050a22 50%, #030617 100%);
            color: #f8fafc;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        .block-container {
            padding-top: 0.75rem;
            padding-bottom: 1.0rem;
            max-width: 1440px;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #030718 0%, #060c26 55%, #04081b 100%) !important;
            border-right: 1px solid rgba(56, 189, 248, 0.28) !important;
            min-width: 215px !important;
            max-width: 235px !important;
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.0rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }

        .k-side-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 2px 4px 14px 4px;
        }

        .k-side-title {
            font-size: 19px;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.1;
            letter-spacing: -0.02em;
        }

        .k-side-sub {
            font-size: 10.5px;
            font-weight: 500;
            color: #94a3b8;
            margin-top: 2px;
        }

        section[data-testid="stSidebar"] .stButton {
            margin-bottom: 5px !important;
        }

        section[data-testid="stSidebar"] .stButton > button {
            width: 100% !important;
            justify-content: flex-start !important;
            text-align: left !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            padding: 8px 13px !important;
            border-radius: 10px !important;
        }

        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            color: #cbd5e1 !important;
        }

        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background: rgba(59, 130, 246, 0.14) !important;
            color: #ffffff !important;
        }

        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.92) 0%, rgba(79, 70, 229, 0.85) 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(96, 165, 250, 0.65) !important;
            box-shadow: 0 0 20px rgba(59, 130, 246, 0.42) !important;
        }

        .k-side-bot-card {
            margin-top: 14px;
            background: linear-gradient(165deg, rgba(13, 24, 62, 0.88), rgba(6, 12, 34, 0.95));
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 15px;
            padding: 12px 10px;
            text-align: center;
            box-shadow: 0 8px 24px rgba(1, 4, 18, 0.75);
        }

        .k-side-tagline {
            font-size: 12px;
            font-weight: 700;
            color: #f1f5f9;
            line-height: 1.32;
            margin-top: 5px;
        }

        .rag-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(23, 35, 76, 0.85);
            border: 1px solid rgba(96, 165, 250, 0.55);
            color: #93c5fd;
            font-size: 10.5px;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 6px;
            box-shadow: 0 0 14px rgba(59, 130, 246, 0.28);
        }

        .hero-title {
            margin: 0;
            font-size: 38px;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #ffffff;
            line-height: 1.06;
            text-shadow: 0 0 28px rgba(99, 102, 241, 0.35);
        }

        .hero-sub {
            margin: 6px 0 0 0;
            font-size: 13px;
            color: #cbd5e1;
            font-weight: 400;
            line-height: 1.42;
        }

        .neon-stat-card {
            background: linear-gradient(165deg, rgba(16, 27, 68, 0.90) 0%, rgba(7, 13, 35, 0.96) 100%);
            border: 1.5px solid rgba(96, 165, 250, 0.58);
            border-radius: 15px;
            padding: 12px 6px;
            text-align: center;
            box-shadow:
                0 0 22px rgba(56, 189, 248, 0.20),
                inset 0 0 12px rgba(99, 102, 241, 0.14);
        }

        .neon-stat-num {
            font-size: 24px;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.15;
            margin-top: 3px;
        }

        .neon-stat-lbl {
            font-size: 11px;
            font-weight: 600;
            color: #94a3b8;
            margin-top: 2px;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(165deg, rgba(10, 19, 50, 0.92) 0%, rgba(5, 10, 28, 0.96) 100%) !important;
            border: 1.5px solid rgba(56, 189, 248, 0.65) !important;
            border-radius: 18px !important;
            padding: 12px 15px !important;
            box-shadow:
                0 0 26px rgba(37, 99, 235, 0.25),
                0 0 10px rgba(56, 189, 248, 0.16),
                inset 0 0 16px rgba(59, 130, 246, 0.10) !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] > div,
        div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }

        .panel-title {
            font-size: 15.5px;
            font-weight: 700;
            color: #ffffff;
            line-height: 1.2;
        }

        .panel-sub {
            font-size: 11px;
            color: #94a3b8;
            margin-top: 2px;
        }

        .drop-box-top {
            background: rgba(8, 16, 44, 0.80);
            border: 1.5px dashed rgba(96, 165, 250, 0.48);
            border-bottom: none;
            border-radius: 14px 14px 0 0;
            padding: 10px 10px 3px 10px;
            text-align: center;
            margin-top: 8px;
        }

        .drop-title {
            font-size: 13px;
            font-weight: 700;
            color: #f8fafc;
            margin-top: 4px;
        }

        .drop-or {
            font-size: 10.5px;
            color: #94a3b8;
            margin-top: 1px;
        }

        div[data-testid="stFileUploader"] section {
            background: rgba(8, 16, 44, 0.80) !important;
            border: 1.5px dashed rgba(96, 165, 250, 0.48) !important;
            border-top: none !important;
            border-radius: 0 0 14px 14px !important;
            padding: 4px 12px 10px 12px !important;
        }

        div[data-testid="stFileUploader"] section > div:first-child {
            display: none !important;
        }

        div[data-testid="stFileUploader"] section span,
        div[data-testid="stFileUploader"] section small {
            color: #94a3b8 !important;
        }

        div[data-testid="stFileUploader"] button,
        div[data-testid="stFileUploader"] button * {
            background: transparent !important;
            color: #ffffff !important;
        }

        div[data-testid="stFileUploader"] button {
            background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 55%, #2563eb 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(167, 139, 250, 0.55) !important;
            border-radius: 10px !important;
            padding: 7px 22px !important;
            font-size: 12.5px !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 20px rgba(109, 40, 217, 0.48) !important;
        }

        div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div {
            background-color: rgba(15, 26, 64, 0.92) !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(96, 165, 250, 0.35) !important;
            border-radius: 9px !important;
        }

        .uploaded-file-card {
            background: rgba(12, 22, 56, 0.88);
            border: 1px solid rgba(96, 165, 250, 0.34);
            border-radius: 11px;
            padding: 8px 11px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-top: 5px;
        }

        .uploaded-file-name {
            font-size: 12px;
            font-weight: 700;
            color: #f8fafc;
        }

        .uploaded-file-meta {
            font-size: 10.5px;
            color: #94a3b8;
        }

        .upload-ok-banner {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.25), rgba(5, 150, 105, 0.16));
            border: 1px solid rgba(52, 211, 153, 0.58);
            color: #a7f3d0;
            border-radius: 10px;
            padding: 7px 11px;
            font-size: 11.5px;
            font-weight: 600;
            margin-top: 6px;
        }

        .voice-header {
            font-size: 12px;
            font-weight: 700;
            color: #93c5fd;
            margin-top: 10px;
            margin-bottom: 4px;
        }

        .try-label {
            font-size: 11.5px;
            font-weight: 700;
            color: #e2e8f0;
            margin-bottom: 5px;
        }

        .user-bubble-row {
            display: flex;
            justify-content: flex-end;
            align-items: center;
            gap: 10px;
            margin: 8px 0 4px 0;
        }

        .user-bubble {
            background: linear-gradient(90deg, #4f46e5 0%, #6d28d9 100%);
            border: 1px solid rgba(167, 139, 250, 0.48);
            color: #ffffff;
            border-radius: 11px;
            padding: 8px 15px;
            font-size: 12.5px;
            font-weight: 600;
            box-shadow: 0 4px 16px rgba(79, 70, 229, 0.35);
        }

        .user-meta-time {
            text-align: right;
            font-size: 10px;
            color: #94a3b8;
            margin-right: 42px;
            margin-bottom: 6px;
        }

        .bot-panel-box {
            background: linear-gradient(155deg, rgba(20, 32, 74, 0.90) 0%, rgba(11, 18, 46, 0.94) 100%);
            border: 1px solid rgba(129, 140, 248, 0.36);
            border-radius: 15px;
            padding: 12px 15px;
            box-shadow: 0 8px 24px rgba(1, 4, 18, 0.50);
        }

        .bot-title-blue {
            font-size: 12.5px;
            font-weight: 700;
            color: #60a5fa;
            margin-bottom: 3px;
        }

        .bot-ready-head {
            font-size: 13px;
            font-weight: 700;
            color: #ffffff;
        }

        .bot-ready-desc {
            font-size: 12px;
            color: #cbd5e1;
            margin-top: 2px;
            line-height: 1.42;
        }

        .bot-ts {
            text-align: right;
            font-size: 10px;
            color: #94a3b8;
            margin-top: 5px;
        }

        div[data-testid="stChatInput"],
        div[data-testid="stChatInput"] > div,
        div[data-testid="stChatInput"] > div > div,
        div[data-testid="stChatInput"] textarea {
            background-color: rgba(10, 18, 46, 0.94) !important;
            color: #f8fafc !important;
            caret-color: #60a5fa !important;
        }

        div[data-testid="stChatInput"] {
            border: 1.5px solid rgba(96, 165, 250, 0.58) !important;
            border-radius: 13px !important;
            box-shadow: 0 0 18px rgba(59, 130, 246, 0.20) !important;
        }

        div[data-testid="stChatInput"] textarea::placeholder {
            color: #94a3b8 !important;
        }

        div[data-testid="stChatInput"] button {
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 9px !important;
        }

        div[data-testid="stMainBlockContainer"] .stButton > button,
        div[data-testid="stMainBlockContainer"] .stDownloadButton > button {
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 11px !important;
            white-space: nowrap !important;
        }

        div[data-testid="stMainBlockContainer"] .stButton > button:not([kind="primary"]),
        div[data-testid="stMainBlockContainer"] .stDownloadButton > button {
            background: rgba(18, 29, 66, 0.88) !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(96, 165, 250, 0.36) !important;
        }

        div[data-testid="stMainBlockContainer"] .stButton > button:not([kind="primary"]):hover,
        div[data-testid="stMainBlockContainer"] .stDownloadButton > button:hover {
            background: rgba(37, 99, 235, 0.38) !important;
            border-color: rgba(147, 197, 253, 0.68) !important;
            color: #ffffff !important;
        }

        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563eb 0%, #4f46e5 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(129, 140, 248, 0.58) !important;
            box-shadow: 0 4px 18px rgba(37, 99, 235, 0.38) !important;
        }

        .k-bottom-bar {
            margin-top: 10px;
            padding-top: 6px;
            border-top: 1px solid rgba(96, 165, 250, 0.16);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 11px;
            color: #94a3b8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_groq_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def chat_with_groq(messages: list[dict], api_key: str, temperature: float = 0.2) -> str:
    selected = st.session_state.get("selected_model", "llama-3.1-8b-instant")
    candidates = []
    if selected and selected != "auto":
        candidates.append(selected)
    for m in ("llama-3.1-8b-instant", "llama-3.3-70b-versatile"):
        if m not in candidates:
            candidates.append(m)

    errors = []
    for model_name in candidates[:2]:
        try:
            client = Groq(api_key=api_key, timeout=12.0, max_retries=0)
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=850,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                st.session_state.last_used_model = model_name
                st.session_state.last_api_status = f"Live Groq ({model_name})"
                return content
        except Exception as err:
            errors.append(f"{model_name}: {err}")

    raise RuntimeError(" | ".join(errors[-2:]) if errors else "Groq unavailable")


def split_into_chunks(text: str, source_label: str, chunk_size: int = 900, overlap: int = 150) -> list[dict]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append({"source": source_label, "text": piece})
        start += max(1, chunk_size - overlap)
    return chunks


@st.cache_data(show_spinner=False)
def parse_bytes_to_chunks(file_name: str, raw_bytes: bytes) -> tuple[list[dict], list[str], list[int]]:
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        reader = PdfReader(BytesIO(raw_bytes))
        pdf_doc = None
        all_chunks = []
        page_texts = []
        ocr_pages = []

        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()

            if len(page_text) < 15 and pdfium is not None:
                try:
                    if pdf_doc is None:
                        pdf_doc = pdfium.PdfDocument(raw_bytes)
                    pil_img = pdf_doc[page_idx - 1].render(scale=1.5).to_pil()
                    img_buf = BytesIO()
                    pil_img.save(img_buf, format="PNG")
                    ocr_out, _ = get_ocr_engine()(img_buf.getvalue())
                    if ocr_out:
                        ocr_lines = [item[1] for item in ocr_out if len(item) > 1 and item[1]]
                        page_text = re.sub(r"\s+", " ", " ".join(ocr_lines)).strip()
                        if page_text:
                            ocr_pages.append(page_idx)
                except Exception:
                    pass

            page_texts.append(page_text)
            all_chunks.extend(split_into_chunks(page_text, f"Page {page_idx}"))

        return all_chunks, page_texts, ocr_pages

    decoded_text = raw_bytes.decode("utf-8", errors="replace")

    if lower_name.endswith(".csv"):
        reader = csv.DictReader(StringIO(decoded_text))
        row_chunks = []
        for idx, row in enumerate(reader, start=1):
            row_str = " | ".join([f"{k}: {v}" for k, v in row.items() if k is not None])
            row_chunks.extend(split_into_chunks(row_str, f"Row {idx}", chunk_size=700, overlap=80))
        chunks = row_chunks if row_chunks else split_into_chunks(decoded_text, "CSV Data")
        return chunks, [decoded_text.strip()], []

    if lower_name.endswith(".json"):
        try:
            parsed = json.loads(decoded_text)
            pretty_json = json.dumps(parsed, indent=2, ensure_ascii=False)
        except Exception:
            pretty_json = decoded_text
        return split_into_chunks(pretty_json, "JSON Data"), [pretty_json.strip()], []

    chunks = split_into_chunks(decoded_text, "Text Section")
    return chunks, [decoded_text.strip()], []


def extract_proof_line(chunk_text: str, query: str) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।॥])\s+", chunk_text or "") if len(s.strip()) >= 15]
    if not sentences:
        return (chunk_text or "")[:160].strip()
    words = {w.lower() for w in re.findall(r"\w{3,}", query or "")}
    if not words:
        return sentences[0][:180]
    best_s = max(sentences, key=lambda s: sum(s.lower().count(w) for w in words))
    return best_s[:180]


def retrieve_relevant_chunks(question: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    words = {w.lower() for w in re.findall(r"\w{3,}", question)}
    if not words:
        best = chunks[:top_k]
    else:
        scored = []
        for item in chunks:
            lower_text = item["text"].lower()
            score = sum(lower_text.count(w) for w in words)
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        best = [item for score, item in scored if score > 0][:top_k]
        if not best:
            best = chunks[:top_k]

    enriched = []
    for item in best:
        copied = dict(item)
        copied["proof_line"] = extract_proof_line(item.get("text", ""), question)
        enriched.append(copied)
    return enriched


def local_fallback_answer(question: str, chunks: list[dict]) -> str:
    sentences = []
    for c in chunks[:4]:
        for s in re.split(r"(?<=[.!?])\s+", c.get("text", "")):
            s_clean = s.strip()
            if 25 <= len(s_clean) <= 220 and s_clean not in sentences:
                sentences.append(f"[{c.get('source', 'Doc')}] {s_clean}")
            if len(sentences) >= 5:
                break
        if len(sentences) >= 5:
            break

    if not sentences:
        sentences = [f"[{c.get('source', 'Doc')}] {c.get('text', '')[:180]}" for c in chunks[:3]]

    if question == "__STUDY_KEY_POINTS__":
        bullets = "\n".join([f"- {pt}" for pt in sentences[:5]])
        return f"**Key Revision Points (from document):**\n\n{bullets}"

    if question == "__STUDY_MCQS__":
        mcqs = []
        for idx, pt in enumerate(sentences[:3], start=1):
            clean_pt = re.sub(r"^\[[^\]]+\]\s*", "", pt)
            words = [w for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{3,}\b", clean_pt)]
            key_term = words[0] if words else "Document Topic"
            distractors = ["Page Life Cycle", "ViewState", "PostBack", "Session State"]
            opts = [key_term] + [d for d in distractors if d.lower() != key_term.lower()][:3]
            mcqs.append(
                f"**Question {idx}:** Which key concept or statement appears in the uploaded document?\n"
                f"- **A)** {opts[0]}\n"
                f"- **B)** {opts[1]}\n"
                f"- **C)** {opts[2]}\n"
                f"- **D)** {opts[3]}\n"
                f"- **Answer:** A — {clean_pt[:120]}"
            )
        return "\n\n".join(mcqs)

    if question == "__BLIND_SPOT_CHECK__":
        asked_qs = [t.get("question", "") for t in st.session_state.chat_history]
        asked_summary = ", ".join(asked_qs[-5:]) if asked_qs else "None yet"
        pts = "\n".join([f"- {pt}" for pt in sentences[:4]])
        return (
            f"**Exam / Viva Blind Spot Check**\n\n"
            f"- **Recently Covered:** {asked_summary}\n"
            f"- **Potential Blind Spots to Revise:**\n{pts}\n"
            f"- **Likely 2-Mark Question:** Define the core term and key steps highlighted in the document.\n"
            f"- **Likely 5-Mark Question:** Explain the workflow, architecture, or practical examples with clear points."
        )

    matched = retrieve_relevant_chunks(question, chunks, top_k=3)
    excerpts = "\n\n".join([f"- **{m['source']}:** {m['text'][:240]}" for m in matched])
    return f"**Relevant Document Findings:**\n\n{excerpts}"


def ask_groq_about_doc(question: str, relevant_chunks: list[dict], api_key: str, bilingual: bool = False, bi_lang: str = "Gujarati") -> str:
    context_block = "\n\n".join([f"[{c['source']}]: {c['text'][:550]}" for c in relevant_chunks[:3]])
    if bilingual:
        prompt = (
            f"Using the context below, answer the question in TWO clear sections:\n"
            f"1) **Simple English:** concise explanation.\n"
            f"2) **Simple {bi_lang}:** clear {bi_lang} explanation.\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}"
        )
    else:
        prompt = (
            "Answer the user's question concisely using the document context below. "
            "If asked in Gujarati or Hindi, reply in that language.\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}"
        )
    return chat_with_groq(
        messages=[
            {"role": "system", "content": "You are KinetixRAG Assistant. Be concise, structured, and accurate."},
            {"role": "user", "content": prompt},
        ],
        api_key=api_key,
        temperature=0.2,
    )


def generate_study_pack(mode: str, chunks: list[dict], api_key: str) -> str:
    context = "\n\n".join([f"[{c['source']}]: {c['text'][:500]}" for c in chunks[:3]])
    if mode == "Key Points":
        instruction = (
            "List the 5 most important revision bullet points clearly. "
            "Use clean bullet points only (NO markdown tables)."
        )
    elif mode == "Blind Spot":
        asked_qs = [t.get("question", "") for t in st.session_state.chat_history]
        covered_str = ", ".join(asked_qs[-6:]) if asked_qs else "None yet"
        instruction = (
            f"The user has asked: {covered_str}.\n"
            "Identify 3 likely knowledge blind spots from the context that were not yet explored, "
            "plus 1 two-mark exam question and 1 five-mark exam question. "
            "Use clean bullet points only (NO markdown tables)."
        )
    else:
        instruction = (
            "Write 3 multiple-choice questions strictly in this clean format (NO markdown tables):\n\n"
            "**Question 1:** <question text>\n"
            "- **A)** <option A>\n"
            "- **B)** <option B>\n"
            "- **C)** <option C>\n"
            "- **D)** <option D>\n"
            "- **Answer:** <letter> — <short explanation>\n\n"
            "Repeat for Question 2 and Question 3."
        )
    return chat_with_groq(
        messages=[
            {"role": "system", "content": "You are KinetixRAG Study Assistant. Never use markdown tables."},
            {"role": "user", "content": f"{instruction}\n\nContext:\n{context}"},
        ],
        api_key=api_key,
        temperature=0.25,
    )


def build_diff_summary(doc1_chunks: list[dict], doc2_chunks: list[dict], name1: str, name2: str, api_key: str) -> str:
    txt1 = " ".join([c.get("text", "") for c in doc1_chunks])[:1800]
    txt2 = " ".join([c.get("text", "") for c in doc2_chunks])[:1800]

    lines1 = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt1) if len(s.strip()) > 15]
    lines2 = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt2) if len(s.strip()) > 15]
    diff_raw = "\n".join(list(difflib.unified_diff(lines1[:40], lines2[:40], fromfile=name1, tofile=name2, lineterm=""))[:45])

    if api_key and diff_raw.strip():
        try:
            return chat_with_groq(
                messages=[
                    {"role": "system", "content": "You compare two document versions clearly and concisely."},
                    {
                        "role": "user",
                        "content": (
                            f"Compare {name1} vs {name2} from this diff/context.\n"
                            "Give short bullets under **Added / New**, **Modified / Changed**, and **Removed / Missing**.\n\n"
                            f"Diff:\n{diff_raw[:1600]}\n\nDoc2 Sample:\n{txt2[:700]}"
                        ),
                    },
                ],
                api_key=api_key,
                temperature=0.2,
            )
        except Exception:
            pass

    added = [ln[1:].strip() for ln in diff_raw.splitlines() if ln.startswith("+") and not ln.startswith("+++")][:4]
    removed = [ln[1:].strip() for ln in diff_raw.splitlines() if ln.startswith("-") and not ln.startswith("---")][:4]
    add_md = "\n".join([f"- {a}" for a in added]) if added else "- No major new lines detected."
    rem_md = "\n".join([f"- {r}" for r in removed]) if removed else "- No major removed lines detected."
    return f"**What Changed ({html.escape(name1)} vs {html.escape(name2)})**\n\n**Added / New:**\n{add_md}\n\n**Removed / Missing:**\n{rem_md}"


def build_one_minute_briefing(chunks: list[dict], target_lang: str, api_key: str) -> str:
    context = " ".join([c.get("text", "") for c in chunks[:4]])[:1800]
    if api_key:
        try:
            script = chat_with_groq(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Create a crisp 60-second audio briefing script in {target_lang} "
                            "(around 110-130 words, spoken style, no markdown symbols or bullets)."
                        ),
                    },
                    {"role": "user", "content": f"Summarize key takeaways for a quick 1-minute listen:\n{context}"},
                ],
                api_key=api_key,
                temperature=0.25,
            )
            return re.sub(r"[*_#`]+", "", script).strip()
        except Exception:
            pass

    fallback_lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if len(s.strip()) > 20][:4]
    return " ".join(fallback_lines) if fallback_lines else context[:450]


def get_voice_source_text(pages: list[str], chunks: list[dict], selection: str) -> str:
    if selection == "All Pages":
        if pages:
            return " ".join([p for p in pages if p]).strip()
        return " ".join([c.get("text", "") for c in chunks]).strip()

    if selection.startswith("Page "):
        try:
            page_num = int(selection.split(" ")[1]) - 1
            if 0 <= page_num < len(pages):
                return pages[page_num].strip()
        except Exception:
            pass
    return " ".join([c.get("text", "") for c in chunks]).strip()


def clean_repeated_phrases(text: str) -> str:
    if not text:
        return ""
    words = text.split()
    dedup_words = []
    repeat_count = 0
    for w in words:
        if dedup_words and dedup_words[-1] == w:
            repeat_count += 1
            if repeat_count < 2:
                dedup_words.append(w)
        else:
            repeat_count = 0
            dedup_words.append(w)

    joined = " ".join(dedup_words)
    joined = re.sub(r"((\S+\s+\S+))(?:\s+\1){1,}", r"\1", joined)
    return re.sub(r"\s+", " ", joined).strip()


@st.cache_data(show_spinner=False)
def cached_translate_segment(segment: str, target_lang: str, api_key: str, selected_model: str) -> str:
    prev_selected = st.session_state.get("selected_model", "llama-3.1-8b-instant")
    try:
        st.session_state.selected_model = selected_model or "llama-3.1-8b-instant"
        out = chat_with_groq(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Translate directly into simple spoken {target_lang}. "
                        "Never repeat words. Do not add markdown symbols (*, #, -)."
                    ),
                },
                {"role": "user", "content": segment},
            ],
            api_key=api_key,
            temperature=0.0,
        )
        return clean_repeated_phrases(out)
    finally:
        st.session_state.selected_model = prev_selected


def prepare_narration_script(raw_text: str, target_lang: str, api_key: str) -> str:
    clean_raw = re.sub(r"\s+", " ", (raw_text or "")).strip()
    if not clean_raw:
        raise ValueError("No readable text found for the selected page/document.")
    if target_lang == "English":
        return clean_raw
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required for Hindi or Gujarati translation.")

    active_model = st.session_state.get("selected_model", "llama-3.1-8b-instant")
    segments = [clean_raw[i : i + 900] for i in range(0, len(clean_raw), 900)]
    translated_parts = []
    for seg in segments:
        out = cached_translate_segment(seg, target_lang, api_key, active_model)
        if out:
            translated_parts.append(out)
    return clean_repeated_phrases(" ".join(translated_parts))


def split_for_live_reading(text: str, max_len: int = 210) -> list[str]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    marked = re.sub(
        r"\s+(?=(?:Question\s+\d+|Option\s+[A-D]|[A-D]\)|Answer\s*:))",
        " | ",
        cleaned,
        flags=re.IGNORECASE,
    )
    raw_units = [u.strip() for u in marked.split(" | ") if u.strip()]
    parts = []
    for unit in raw_units:
        sentences = re.split(r"(?<=[.!?।॥])\s+", unit)
        current = ""
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if len(current) + len(s) + 1 <= max_len:
                current = (current + " " + s).strip()
            else:
                if current:
                    parts.append(current)
                for i in range(0, len(s), max_len):
                    sub = s[i : i + max_len].strip()
                    if sub:
                        parts.append(sub)
                current = ""
        if current:
            parts.append(current)
    return parts


def prepare_answer_speech_text(raw_answer: str) -> tuple[str, str]:
    clean_ans = re.sub(r"<[^>]+>", " ", raw_answer or "")
    clean_ans = re.sub(r"\|\s*", " ", clean_ans)
    clean_ans = re.sub(r"[*_#`<>={}\[\]|~^]+", " ", clean_ans)
    cleaned_str = re.sub(r"\s+", " ", clean_ans).strip()
    if re.search(r"[\u0A80-\u0AFF]", cleaned_str):
        lang = "gu-IN"
    elif re.search(r"[\u0900-\u097F]", cleaned_str):
        lang = "hi-IN"
    else:
        lang = "en-IN"
    return cleaned_str, lang


def render_turn_audio_bar(turn_idx: int, raw_answer: str, nonce: str):
    cleaned_str, ans_lang = prepare_answer_speech_text(raw_answer)
    if not cleaned_str:
        return

    rate_options = [0.85, 0.95, 1.0, 1.15, 1.3]
    curr_r = st.session_state.get("answer_speech_rate", 1.0)
    r_idx = rate_options.index(curr_r) if curr_r in rate_options else 2

    ans_bar_l, ans_bar_r = st.columns([3.8, 1.0], gap="small")
    with ans_bar_r:
        chosen_ans_rate = st.selectbox(
            "Answer Speed",
            rate_options,
            index=r_idx,
            key=f"ans_rate_select_{turn_idx}",
            label_visibility="collapsed",
        )
        if chosen_ans_rate != st.session_state.answer_speech_rate:
            st.session_state.answer_speech_rate = chosen_ans_rate
            st.session_state.active_spoken_nonce = f"rate_{turn_idx}_{chosen_ans_rate}_{datetime.now().strftime('%H%M%S%f')}"
            st.rerun()

    spoken_parts = split_for_live_reading(cleaned_str, max_len=210)
    ans_parts_json = json.dumps(spoken_parts, ensure_ascii=False)
    ans_rate_val = float(st.session_state.get("answer_speech_rate", 1.0))

    with ans_bar_l:
        components.html(
            f"""
            <!-- turn_{turn_idx}_{html.escape(nonce)} -->
            <div style="background:rgba(12,22,56,0.92);border:1px solid rgba(96,165,250,0.42);border-radius:10px;padding:8px 10px;color:#f8fafc;font-family:sans-serif;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <button onclick="playAns()" style="background:#2563eb;color:#fff;border:none;border-radius:6px;padding:4px 10px;cursor:pointer;font-size:11px;font-weight:700;">▶ Play Answer #{turn_idx + 1}</button>
                <button onclick="pauseAns()" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:4px 9px;cursor:pointer;font-size:11px;font-weight:600;">⏸ Pause</button>
                <button onclick="stopAns()" style="background:#7f1d1d;color:#fff;border:none;border-radius:6px;padding:4px 9px;cursor:pointer;font-size:11px;font-weight:600;">⏹ Stop</button>
                <span id="ansVoiceLabel" style="font-size:11px;color:#cbd5e1;">Answer #{turn_idx + 1} ready ({ans_lang} • {ans_rate_val}x)</span>
            </div>
            <script>
                const ansParts = {ans_parts_json};
                const targetAnsLang = "{ans_lang}";
                const ansRate = {ans_rate_val};
                const ansPrefix = targetAnsLang.split("-")[0].toLowerCase();
                let aIdx = 0;
                let aStopped = false;
                let aKeepAlive = null;

                function pickAnsVoice() {{
                    const voices = window.speechSynthesis.getVoices() || [];
                    if (!voices.length) return null;
                    let v = voices.find(item => (item.lang || "").toLowerCase() === targetAnsLang.toLowerCase() && /natural|google|microsoft|neural/i.test(item.name));
                    if (v) return v;
                    v = voices.find(item => (item.lang || "").toLowerCase() === targetAnsLang.toLowerCase());
                    if (v) return v;
                    v = voices.find(item => (item.lang || "").toLowerCase().startsWith(ansPrefix));
                    return v || null;
                }}

                function clearAKeep() {{
                    clearInterval(aKeepAlive);
                }}

                function startAKeep() {{
                    clearAKeep();
                    aKeepAlive = setInterval(() => {{
                        if (window.speechSynthesis && window.speechSynthesis.speaking && !window.speechSynthesis.paused) {{
                            window.speechSynthesis.pause();
                            window.speechSynthesis.resume();
                        }}
                    }}, 8000);
                }}

                function describePart(txt) {{
                    if (/^question\\s+\\d+/i.test(txt)) return "Question";
                    if (/^(option\\s+)?[a-d]\\)/i.test(txt)) return "Option";
                    if (/^answer\\b/i.test(txt)) return "Answer";
                    return "Part";
                }}

                function speakAnsPart() {{
                    if (aStopped || aIdx >= ansParts.length) {{
                        clearAKeep();
                        const lbl = document.getElementById("ansVoiceLabel");
                        if (lbl) lbl.textContent = "Answer #{turn_idx + 1} finished (" + ansRate + "x)";
                        return;
                    }}
                    const currText = ansParts[aIdx];
                    const u = new SpeechSynthesisUtterance(currText);
                    const chosen = pickAnsVoice();
                    if (chosen) {{
                        u.voice = chosen;
                        u.lang = chosen.lang || targetAnsLang;
                    }} else {{
                        u.lang = targetAnsLang;
                    }}
                    const lbl = document.getElementById("ansVoiceLabel");
                    if (lbl) lbl.textContent = "[Ans #{turn_idx + 1} • " + describePart(currText) + " " + (aIdx + 1) + "/" + ansParts.length + " • " + ansRate + "x] " + currText.slice(0, 50) + (currText.length > 50 ? "..." : "");
                    u.rate = ansRate;
                    u.pitch = 1.0;
                    u.onend = () => {{
                        aIdx++;
                        if (!aStopped && aIdx < ansParts.length) setTimeout(speakAnsPart, 220);
                        else {{
                            clearAKeep();
                            if (lbl) lbl.textContent = "Answer #{turn_idx + 1} finished (" + ansRate + "x)";
                        }}
                    }};
                    u.onerror = () => {{
                        aIdx++;
                        if (!aStopped && aIdx < ansParts.length) setTimeout(speakAnsPart, 220);
                        else clearAKeep();
                    }};
                    window.speechSynthesis.speak(u);
                }}

                function playAns() {{
                    if (!window.speechSynthesis) return;
                    if (window.speechSynthesis.paused) {{
                        window.speechSynthesis.resume();
                        startAKeep();
                        return;
                    }}
                    window.speechSynthesis.cancel();
                    aStopped = false;
                    aIdx = 0;
                    startAKeep();
                    setTimeout(() => {{
                        window.speechSynthesis.cancel();
                        speakAnsPart();
                    }}, 140);
                }}

                function pauseAns() {{
                    if (window.speechSynthesis && window.speechSynthesis.speaking && !window.speechSynthesis.paused) {{
                        window.speechSynthesis.pause();
                        clearAKeep();
                    }}
                }}

                function stopAns() {{
                    aStopped = true;
                    clearAKeep();
                    if (window.speechSynthesis) window.speechSynthesis.cancel();
                }}

                if (window.speechSynthesis && window.speechSynthesis.onvoiceschanged !== undefined) {{
                    window.speechSynthesis.onvoiceschanged = () => pickAnsVoice();
                }}
                if (window.speechSynthesis) window.speechSynthesis.cancel();
                setTimeout(playAns, 100);
            </script>
            """,
            height=56,
        )


def build_chat_export_text() -> str:
    lines = [
        f"KinetixRAG Session Export ({datetime.now().strftime('%Y-%m-%d %I:%M %p')})",
        f"Document: {st.session_state.loaded_file_name or 'None'}",
        "=" * 50,
        "",
    ]
    for idx, turn in enumerate(st.session_state.chat_history, start=1):
        lines.append(f"[{idx}] ({turn.get('time', '')}) Q: {turn['question']}")
        lines.append(f"A: {turn['answer']}")
        lines.append("-" * 50)
    return "\n".join(lines)


def run_query(question: str):
    timestamp = datetime.now().strftime("%I:%M %p")
    groq_key = get_groq_key()
    st.session_state.active_spoken_turn = None
    st.session_state.active_spoken_nonce = ""

    if not st.session_state.doc_chunks:
        ans = "Please upload a PDF, TXT, CSV, or JSON file in Document Control on the left and process it."
        st.session_state.chat_history.append(
            {"question": question, "answer": ans, "sources": [], "time": timestamp}
        )
        return

    if question == "__STUDY_KEY_POINTS__":
        display_q = "Key Revision Points"
        if groq_key:
            try:
                ans = generate_study_pack("Key Points", st.session_state.doc_chunks, groq_key)
            except Exception as err:
                st.session_state.last_api_status = f"Local fallback ({err})"
                ans = local_fallback_answer("__STUDY_KEY_POINTS__", st.session_state.doc_chunks)
        else:
            st.session_state.last_api_status = "Local mode (no GROQ_API_KEY)"
            ans = local_fallback_answer("__STUDY_KEY_POINTS__", st.session_state.doc_chunks)
        st.session_state.chat_history.append(
            {"question": display_q, "answer": ans, "sources": st.session_state.doc_chunks[:3], "time": timestamp}
        )
        return

    if question == "__STUDY_MCQS__":
        display_q = "Practice MCQs"
        if groq_key:
            try:
                ans = generate_study_pack("MCQs", st.session_state.doc_chunks, groq_key)
            except Exception as err:
                st.session_state.last_api_status = f"Local fallback ({err})"
                ans = local_fallback_answer("__STUDY_MCQS__", st.session_state.doc_chunks)
        else:
            st.session_state.last_api_status = "Local mode (no GROQ_API_KEY)"
            ans = local_fallback_answer("__STUDY_MCQS__", st.session_state.doc_chunks)
        st.session_state.chat_history.append(
            {"question": display_q, "answer": ans, "sources": st.session_state.doc_chunks[:3], "time": timestamp}
        )
        return

    if question == "__BLIND_SPOT_CHECK__":
        display_q = "Exam / Viva Blind Spot Check"
        if groq_key:
            try:
                ans = generate_study_pack("Blind Spot", st.session_state.doc_chunks, groq_key)
            except Exception as err:
                st.session_state.last_api_status = f"Local fallback ({err})"
                ans = local_fallback_answer("__BLIND_SPOT_CHECK__", st.session_state.doc_chunks)
        else:
            st.session_state.last_api_status = "Local mode (no GROQ_API_KEY)"
            ans = local_fallback_answer("__BLIND_SPOT_CHECK__", st.session_state.doc_chunks)
        st.session_state.chat_history.append(
            {"question": display_q, "answer": ans, "sources": st.session_state.doc_chunks[:3], "time": timestamp}
        )
        return

    if question == "__DIFF_COMPARE__":
        display_q = f"Compare: {st.session_state.loaded_file_name} vs {st.session_state.compare_file_name or 'Second File'}"
        if st.session_state.compare_chunks:
            ans = build_diff_summary(
                st.session_state.doc_chunks,
                st.session_state.compare_chunks,
                st.session_state.loaded_file_name or "File 1",
                st.session_state.compare_file_name or "File 2",
                groq_key,
            )
        else:
            ans = "Please upload a second file under 'Compare Version / File 2' in Document Control first."
        st.session_state.chat_history.append(
            {"question": display_q, "answer": ans, "sources": st.session_state.compare_chunks[:2], "time": timestamp}
        )
        return

    top_chunks = retrieve_relevant_chunks(question, st.session_state.doc_chunks, top_k=st.session_state.top_k_chunks)
    if groq_key:
        try:
            ans = ask_groq_about_doc(
                question,
                top_chunks,
                groq_key,
                bilingual=st.session_state.get("bilingual_mode", False),
                bi_lang=st.session_state.get("bilingual_lang", "Gujarati"),
            )
        except Exception as err:
            st.session_state.last_api_status = f"Local fallback ({err})"
            ans = local_fallback_answer(question, st.session_state.doc_chunks)
    else:
        st.session_state.last_api_status = "Local mode (no GROQ_API_KEY)"
        ans = local_fallback_answer(question, st.session_state.doc_chunks)

    st.session_state.chat_history.append(
        {"question": question, "answer": ans, "sources": top_chunks, "time": timestamp}
    )


def clear_loaded_document():
    st.session_state.doc_chunks = []
    st.session_state.doc_pages = []
    st.session_state.ocr_pages_used = []
    st.session_state.loaded_file_name = ""
    st.session_state.loaded_file_size_kb = 0
    st.session_state.compare_file_name = ""
    st.session_state.compare_chunks = []
    st.session_state.active_file_count = 0
    st.session_state.upload_success_banner = False
    st.session_state.live_speech_parts = []
    st.session_state.pdf_audio_label = ""
    st.session_state.active_spoken_turn = None
    st.session_state.active_spoken_nonce = ""
    st.session_state.mic_transcript = ""


with st.sidebar:
    st.markdown(
        """
        <div class="k-side-brand">
            <svg width="36" height="36" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="sideKGrad" x1="4" y1="4" x2="44" y2="44" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#38BDF8"/>
                        <stop offset="55%" stop-color="#6366F1"/>
                        <stop offset="100%" stop-color="#9333EA"/>
                    </linearGradient>
                </defs>
                <rect x="4" y="4" width="40" height="40" rx="11" fill="url(#sideKGrad)"/>
                <path d="M16 14V34M31 14L20 24L32 34" stroke="#FFFFFF" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <div>
                <div class="k-side-title">KinetixRAG</div>
                <div class="k-side-sub">RAG Powered AI</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("🏠", "Dashboard"),
        ("🕒", "History"),
        ("⚙️", "Settings"),
        ("ℹ️", "About"),
    ]
    for icon, label in nav_items:
        btn_type = "primary" if st.session_state.active_nav == label else "secondary"
        if st.button(f"{icon}   {label}", key=f"nav_{label}", type=btn_type, use_container_width=True):
            st.session_state.active_nav = label
            st.rerun()

    st.markdown(
        """
        <div class="k-side-bot-card">
            <svg width="56" height="50" viewBox="0 0 64 58" fill="none" xmlns="http://www.w3.org/2000/svg">
                <line x1="32" y1="4" x2="32" y2="12" stroke="#93C5FD" stroke-width="2.5" stroke-linecap="round"/>
                <circle cx="32" cy="4" r="3" fill="#38BDF8"/>
                <rect x="14" y="12" width="36" height="26" rx="11" fill="#1E2952" stroke="#60A5FA" stroke-width="2"/>
                <rect x="20" y="19" width="24" height="11" rx="5.5" fill="#090F26"/>
                <circle cx="26.5" cy="24.5" r="2.6" fill="#38BDF8"/>
                <circle cx="37.5" cy="24.5" r="2.6" fill="#38BDF8"/>
                <rect x="20" y="40" width="24" height="12" rx="6" fill="#2563EB" stroke="#93C5FD" stroke-width="1.5"/>
            </svg>
            <div class="k-side-tagline">Smarter Search.<br>Deeper Insights.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

h_left, h_mid, h_s1, h_s2, h_s3 = st.columns([2.25, 1.15, 0.72, 0.72, 0.72], gap="medium")

with h_left:
    st.markdown(
        """
        <div style="padding: 2px 0 4px 0;">
            <div class="rag-pill">✦ RAG Powered AI</div>
            <div class="hero-title">KinetixRAG</div>
            <div class="hero-sub">Upload PDFs, TXT, CSV or JSON files and ask questions<br>for instant answers with advanced RAG technology.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_mid:
    st.markdown(
        """
        <div style="display:flex; justify-content:center; align-items:center; padding-top:4px;">
            <svg width="166" height="92" viewBox="0 0 190 110" fill="none" xmlns="http://www.w3.org/2000/svg">
                <ellipse cx="95" cy="56" rx="78" ry="34" fill="#4F46E5" opacity="0.24"/>
                <g transform="rotate(-12 56 54)">
                    <rect x="34" y="22" width="44" height="58" rx="8" fill="#1E1B4B" stroke="#F87171" stroke-width="2"/>
                    <text x="56" y="54" fill="#FCA5A5" font-size="13" font-weight="800" text-anchor="middle">PDF</text>
                </g>
                <g transform="translate(72, 16)">
                    <rect x="0" y="0" width="46" height="62" rx="8" fill="#172554" stroke="#60A5FA" stroke-width="2"/>
                    <text x="23" y="34" fill="#BFDBFE" font-size="13" font-weight="800" text-anchor="middle">TXT</text>
                </g>
                <g transform="rotate(12 142 54)">
                    <rect x="120" y="22" width="44" height="58" rx="8" fill="#064E3B" stroke="#34D399" stroke-width="2"/>
                    <text x="142" y="54" fill="#A7F3D0" font-size="13" font-weight="800" text-anchor="middle">CSV</text>
                </g>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_s1:
    st.markdown(
        f"""
        <div class="neon-stat-card">
            <div style="font-size:19px;">🗂️</div>
            <div class="neon-stat-num">{st.session_state.active_file_count}</div>
            <div class="neon-stat-lbl">Active Files</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_s2:
    st.markdown(
        f"""
        <div class="neon-stat-card">
            <div style="font-size:19px;">💬</div>
            <div class="neon-stat-num">{len(st.session_state.chat_history)}</div>
            <div class="neon-stat-lbl">Queries</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_s3:
    st.markdown(
        """
        <div class="neon-stat-card">
            <div style="font-size:19px;">⭐</div>
            <div class="neon-stat-num">0</div>
            <div class="neon-stat-lbl">Credits</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

if st.session_state.active_nav == "Dashboard":
    left_col, right_col = st.columns([1.08, 1.92], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display:flex; align-items:center; gap:10px;">
                    <div style="width:34px; height:34px; border-radius:10px; background:linear-gradient(135deg,#2563eb,#4f46e5); display:flex; align-items:center; justify-content:center; font-size:16px;">☁️</div>
                    <div>
                        <div class="panel-title">Document Control</div>
                        <div class="panel-sub">Upload your files to build your knowledge base</div>
                    </div>
                </div>
                <div class="drop-box-top">
                    <svg width="38" height="28" viewBox="0 0 56 44" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M16 36H42C47.5228 36 52 31.5228 52 26C52 20.8403 48.0921 16.5931 43.0736 16.0566C41.2981 9.11942 35.0046 4 27.5 4C18.6634 4 11.5 11.1634 11.5 20C11.5 20.3492 11.5112 20.6958 11.5332 21.0394C7.28397 22.1292 4 25.9844 4 30.6C4 33.5823 6.41766 36 9.4 36H16Z" stroke="#60A5FA" stroke-width="2.6" fill="rgba(59,130,246,0.16)"/>
                        <path d="M28 29V16M28 16L22 22M28 16L34 22" stroke="#93C5FD" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                    <div class="drop-title">Drag &amp; Drop your files here</div>
                    <div class="drop-or">or</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            uploaded_doc = st.file_uploader(
                "Choose Files",
                type=["pdf", "txt", "csv", "json"],
                label_visibility="collapsed",
            )

            st.markdown(
                "<div style='text-align:center; font-size:10.5px; color:#94a3b8; margin-top:4px;'>Supported: PDF, TXT, CSV, JSON</div>",
                unsafe_allow_html=True,
            )

            if st.button("Process & Index Document", type="primary", use_container_width=True):
                if uploaded_doc is not None:
                    raw_bytes = uploaded_doc.getvalue()
                    with st.spinner("Extracting text & indexing..."):
                        chunks, pages, ocr_pages = parse_bytes_to_chunks(uploaded_doc.name, raw_bytes)
                    if chunks:
                        st.session_state.doc_chunks = chunks
                        st.session_state.doc_pages = pages
                        st.session_state.ocr_pages_used = ocr_pages
                        st.session_state.loaded_file_name = uploaded_doc.name
                        st.session_state.loaded_file_size_kb = max(1, round(len(raw_bytes) / 1024))
                        st.session_state.loaded_file_ext = uploaded_doc.name.split(".")[-1].upper()
                        st.session_state.active_file_count = 1
                        st.session_state.chat_history = []
                        st.session_state.upload_success_banner = True
                        st.session_state.live_speech_parts = []
                        st.session_state.pdf_audio_label = ""
                        st.session_state.active_spoken_turn = None
                        st.session_state.active_spoken_nonce = ""
                        st.rerun()
                    else:
                        st.error("Could not extract text from this file.")
                else:
                    st.warning("Please choose a file first.")

            if st.session_state.doc_chunks:
                hdr_f1, hdr_f2 = st.columns([2.2, 1])
                with hdr_f1:
                    st.markdown(
                        f"<div style='font-size:12px; font-weight:700; color:#e2e8f0; margin-top:5px;'>Uploaded Files ({st.session_state.active_file_count})</div>",
                        unsafe_allow_html=True,
                    )
                with hdr_f2:
                    if st.button("🗑️ Clear All", key="clear_uploaded_btn", use_container_width=True):
                        clear_loaded_document()
                        st.rerun()

                st.markdown(
                    f"""
                    <div class="uploaded-file-card">
                        <div style="display:flex; align-items:center; gap:9px;">
                            <div style="background:#ef4444; color:#ffffff; font-size:9.5px; font-weight:800; padding:4px 6px; border-radius:6px;">{html.escape(st.session_state.loaded_file_ext)}</div>
                            <div>
                                <div class="uploaded-file-name">{html.escape(st.session_state.loaded_file_name)}</div>
                                <div class="uploaded-file-meta">{html.escape(st.session_state.loaded_file_ext)} • {st.session_state.loaded_file_size_kb} KB • {len(st.session_state.doc_chunks)} chunks</div>
                            </div>
                        </div>
                        <div style="color:#34d399; font-weight:800; font-size:13px;">✓</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.session_state.upload_success_banner:
                    st.markdown(
                        '<div class="upload-ok-banner">✓ &nbsp;File uploaded successfully!</div>',
                        unsafe_allow_html=True,
                    )

                if st.session_state.ocr_pages_used:
                    ocr_str = ", ".join(str(p) for p in st.session_state.ocr_pages_used)
                    st.caption(f"OCR used on page(s): {ocr_str}")

                with st.expander("🔄 What Changed? (Compare 2nd File)", expanded=False):
                    comp_doc = st.file_uploader(
                        "Upload v2 / Second File",
                        type=["pdf", "txt", "csv", "json"],
                        key="compare_doc_uploader",
                    )
                    if comp_doc is not None:
                        c_chunks, _, _ = parse_bytes_to_chunks(comp_doc.name, comp_doc.getvalue())
                        st.session_state.compare_file_name = comp_doc.name
                        st.session_state.compare_chunks = c_chunks
                        st.caption(f"Loaded {comp_doc.name} ({len(c_chunks)} chunks)")
                    if st.session_state.compare_chunks:
                        if st.button("🔍 Show Diff Summary", key="run_diff_btn", use_container_width=True):
                            st.session_state.pending_question = "__DIFF_COMPARE__"
                            st.rerun()

                st.markdown('<div class="voice-header">🔊 Read &amp; Speak Aloud (Click Any Line)</div>', unsafe_allow_html=True)
                pages_list = st.session_state.get("doc_pages", [])
                scope_options = ["All Pages"] + [f"Page {i}" for i in range(1, len(pages_list) + 1)]
                v_col1, v_col2, v_col3 = st.columns([1, 1, 0.85], gap="small")
                with v_col1:
                    voice_lang = st.selectbox("Language", ["English", "Hindi", "Gujarati"], key="pdf_voice_lang")
                with v_col2:
                    voice_scope = st.selectbox("Part to Read", scope_options, key="pdf_voice_scope")
                with v_col3:
                    voice_rate = st.selectbox("Speed", [0.85, 0.95, 1.05, 1.2], index=1, key="pdf_voice_rate")

                if voice_scope.startswith("Page ") and pages_list:
                    try:
                        p_idx = int(voice_scope.split(" ")[1]) - 1
                        if 0 <= p_idx < len(pages_list):
                            p_chars = len(pages_list[p_idx])
                            ocr_tag = " (OCR)" if (p_idx + 1) in st.session_state.ocr_pages_used else ""
                            st.caption(f"{voice_scope}{ocr_tag}: {p_chars} chars")
                    except Exception:
                        pass

                b_btn1, b_btn2 = st.columns([1.2, 1.0], gap="small")
                with b_btn1:
                    if st.button("Prepare Live Reader", key="gen_pdf_voice_btn", use_container_width=True):
                        try:
                            with st.spinner("Preparing smooth narration..."):
                                src_text = get_voice_source_text(pages_list, st.session_state.doc_chunks, voice_scope)
                                spoken_text = prepare_narration_script(src_text, voice_lang, get_groq_key())
                                st.session_state.live_speech_parts = split_for_live_reading(spoken_text, max_len=210)
                                st.session_state.pdf_audio_lang = voice_lang
                                st.session_state.pdf_audio_label = f"{voice_scope} • {voice_lang} ({voice_rate}x)"
                        except Exception as err:
                            st.error(f"Reader error: {err}")

                with b_btn2:
                    if st.button("🎧 1-Min Briefing", key="gen_briefing_btn", use_container_width=True):
                        try:
                            with st.spinner("Creating 1-min briefing..."):
                                brief_script = build_one_minute_briefing(st.session_state.doc_chunks, voice_lang, get_groq_key())
                                st.session_state.live_speech_parts = split_for_live_reading(brief_script, max_len=210)
                                st.session_state.pdf_audio_lang = voice_lang
                                st.session_state.pdf_audio_label = f"1-Min Briefing • {voice_lang} ({voice_rate}x)"
                        except Exception as err:
                            st.error(f"Briefing error: {err}")

                if st.session_state.live_speech_parts:
                    st.caption(f"Ready: {st.session_state.pdf_audio_label} • Tip: Click any line to jump & speak")
                    bcp_map = {"English": "en-IN", "Hindi": "hi-IN", "Gujarati": "gu-IN"}
                    bcp_lang = bcp_map.get(st.session_state.pdf_audio_lang, "en-IN")
                    parts_json = json.dumps(st.session_state.live_speech_parts, ensure_ascii=False)

                    components.html(
                        f"""
                        <div id="readerWrap" style="background:rgba(12,22,56,0.94);border:1px solid rgba(96,165,250,0.45);border-radius:12px;padding:10px;color:#f8fafc;font-family:sans-serif;">
                            <div style="display:flex;gap:6px;margin-bottom:6px;flex-wrap:wrap;align-items:center;">
                                <button onclick="startSpeak()" style="background:#2563eb;color:#fff;border:none;border-radius:7px;padding:5px 11px;cursor:pointer;font-size:11.5px;font-weight:700;">▶ Speak &amp; Read</button>
                                <button onclick="pauseSpeak()" style="background:#334155;color:#fff;border:none;border-radius:7px;padding:5px 10px;cursor:pointer;font-size:11.5px;font-weight:600;">⏸ Pause</button>
                                <button onclick="stopSpeak()" style="background:#7f1d1d;color:#fff;border:none;border-radius:7px;padding:5px 10px;cursor:pointer;font-size:11.5px;font-weight:600;">⏹ Stop</button>
                                <span id="voiceStatus" style="font-size:10.5px;color:#93c5fd;margin-left:4px;"></span>
                            </div>
                            <div style="width:100%;height:6px;background:rgba(148,163,184,0.20);border-radius:999px;overflow:hidden;margin-bottom:4px;">
                                <div id="readProgressBar" style="width:0%;height:100%;background:linear-gradient(90deg,#38bdf8,#818cf8);transition:width 0.25s ease;"></div>
                            </div>
                            <div id="readProgressText" style="font-size:10.5px;color:#cbd5e1;margin-bottom:6px;">Click any line to start • 0/{len(st.session_state.live_speech_parts)} (0%)</div>
                            <div id="liveReaderBox" style="max-height:285px;overflow-y:auto;scroll-behavior:smooth;font-size:12px;line-height:1.7;color:#cbd5e1;padding:8px 10px;background:rgba(5,10,28,0.85);border:1px solid rgba(96,165,250,0.24);border-radius:8px;"></div>
                        </div>
                        <script>
                            const lines = {parts_json};
                            const targetLang = "{bcp_lang}";
                            const speechRate = {float(voice_rate)};
                            const langPrefix = targetLang.split("-")[0].toLowerCase();
                            let idx = 0;
                            let stopped = false;
                            let keepAliveTimer = null;

                            const box = document.getElementById("liveReaderBox");
                            const statusEl = document.getElementById("voiceStatus");
                            box.innerHTML = lines.map((t, i) => `<span id="line_${{i}}" onclick="jumpToLine(${{i}})" title="Click to speak from here" style="cursor:pointer;padding:2px 4px;border-radius:4px;transition:background 0.2s;">${{t}} </span>`).join("");

                            function fitIframe() {{
                                if (window.frameElement) {{
                                    window.frameElement.style.height = "405px";
                                }}
                            }}
                            setTimeout(fitIframe, 60);

                            function pickBestVoice() {{
                                const voices = window.speechSynthesis.getVoices() || [];
                                if (!voices.length) return null;
                                let v = voices.find(item => (item.lang || "").toLowerCase() === targetLang.toLowerCase() && /natural|google|microsoft|neural/i.test(item.name));
                                if (v) return v;
                                v = voices.find(item => (item.lang || "").toLowerCase() === targetLang.toLowerCase());
                                if (v) return v;
                                v = voices.find(item => (item.lang || "").toLowerCase().startsWith(langPrefix) && /natural|google|microsoft|neural/i.test(item.name));
                                if (v) return v;
                                v = voices.find(item => (item.lang || "").toLowerCase().startsWith(langPrefix));
                                if (v) return v;
                                return voices.find(item => /natural|google|microsoft/i.test(item.name)) || voices[0];
                            }}

                            if (window.speechSynthesis && window.speechSynthesis.onvoiceschanged !== undefined) {{
                                window.speechSynthesis.onvoiceschanged = () => {{
                                    const v = pickBestVoice();
                                    if (v && statusEl) statusEl.textContent = "Voice: " + v.name;
                                }};
                            }}

                            function updateProgress(i) {{
                                const bar = document.getElementById("readProgressBar");
                                const txt = document.getElementById("readProgressText");
                                if (i < 0 || !lines.length) {{
                                    if (bar) bar.style.width = "0%";
                                    if (txt) txt.textContent = "Ready • " + lines.length + " lines";
                                    return;
                                }}
                                const pct = Math.round(((i + 1) / lines.length) * 100);
                                if (bar) bar.style.width = pct + "%";
                                if (txt) txt.textContent = "Line " + (i + 1) + " / " + lines.length + " • " + pct + "%";
                            }}

                            function highlightLine(i) {{
                                updateProgress(i);
                                lines.forEach((_, j) => {{
                                    const el = document.getElementById("line_" + j);
                                    if (el) {{
                                        el.style.background = j === i ? "rgba(56,189,248,0.28)" : "transparent";
                                        el.style.color = j === i ? "#ffffff" : "#94a3b8";
                                        el.style.fontWeight = j === i ? "700" : "400";
                                        if (j === i && box) {{
                                            const topDiff = el.offsetTop - box.scrollTop;
                                            const botDiff = (el.offsetTop + el.offsetHeight) - (box.scrollTop + box.clientHeight);
                                            if (topDiff < 0 || botDiff > 0) {{
                                                box.scrollTop = Math.max(0, el.offsetTop - 40);
                                            }}
                                        }}
                                    }}
                                }});
                            }}

                            function startKeepAlive() {{
                                clearInterval(keepAliveTimer);
                                keepAliveTimer = setInterval(() => {{
                                    if (window.speechSynthesis && window.speechSynthesis.speaking && !window.speechSynthesis.paused) {{
                                        window.speechSynthesis.pause();
                                        window.speechSynthesis.resume();
                                    }}
                                }}, 8000);
                            }}

                            function clearKeepAlive() {{
                                clearInterval(keepAliveTimer);
                            }}

                            function speakNext() {{
                                if (stopped || idx >= lines.length) {{
                                    clearKeepAlive();
                                    highlightLine(-1);
                                    return;
                                }}
                                highlightLine(idx);
                                const utter = new SpeechSynthesisUtterance(lines[idx]);
                                const chosen = pickBestVoice();
                                if (chosen) {{
                                    utter.voice = chosen;
                                    utter.lang = chosen.lang || targetLang;
                                    if (statusEl) statusEl.textContent = "Voice: " + chosen.name;
                                }} else {{
                                    utter.lang = targetLang;
                                }}
                                utter.rate = speechRate;
                                utter.pitch = 1.0;
                                utter.onend = () => {{
                                    idx++;
                                    if (!stopped && idx < lines.length) {{
                                        setTimeout(speakNext, 160);
                                    }} else {{
                                        clearKeepAlive();
                                        highlightLine(-1);
                                    }}
                                }};
                                utter.onerror = () => {{
                                    idx++;
                                    if (!stopped && idx < lines.length) {{
                                        setTimeout(speakNext, 160);
                                    }} else {{
                                        clearKeepAlive();
                                    }}
                                }};
                                window.speechSynthesis.speak(utter);
                            }}

                            function jumpToLine(lineIdx) {{
                                if (!window.speechSynthesis) return;
                                window.speechSynthesis.cancel();
                                stopped = false;
                                idx = lineIdx;
                                startKeepAlive();
                                setTimeout(() => {{
                                    window.speechSynthesis.cancel();
                                    speakNext();
                                }}, 90);
                            }}

                            function startSpeak() {{
                                if (!window.speechSynthesis) return;
                                if (window.speechSynthesis.paused) {{
                                    window.speechSynthesis.resume();
                                    startKeepAlive();
                                    return;
                                }}
                                window.speechSynthesis.cancel();
                                stopped = false;
                                idx = 0;
                                startKeepAlive();
                                setTimeout(() => {{
                                    window.speechSynthesis.cancel();
                                    speakNext();
                                }}, 90);
                            }}

                            function pauseSpeak() {{
                                if (window.speechSynthesis && window.speechSynthesis.speaking && !window.speechSynthesis.paused) {{
                                    window.speechSynthesis.pause();
                                    clearKeepAlive();
                                }}
                            }}

                            function stopSpeak() {{
                                stopped = true;
                                clearKeepAlive();
                                if (window.speechSynthesis) window.speechSynthesis.cancel();
                                highlightLine(-1);
                            }}
                        </script>
                        """,
                        height=405,
                    )

    with right_col:
        with st.container(border=True):
            r_hdr_l, r_hdr_m, r_hdr_r = st.columns([3.0, 1.05, 1.0], gap="small")
            with r_hdr_l:
                st.markdown(
                    """
                    <div style="display:flex; align-items:center; gap:10px;">
                        <div style="width:34px; height:34px; border-radius:10px; background:linear-gradient(135deg,#6366f1,#9333ea); display:flex; align-items:center; justify-content:center; font-size:15px;">💬</div>
                        <div>
                            <div class="panel-title">Ask &amp; Explore</div>
                            <div class="panel-sub">Ask anything about your documents and get instant answers.</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r_hdr_m:
                if st.session_state.chat_history:
                    st.download_button(
                        "⬇️ Export .txt",
                        data=build_chat_export_text(),
                        file_name="kinetixrag_notes.txt",
                        mime="text/plain",
                        key="export_chat_btn",
                        use_container_width=True,
                    )
            with r_hdr_r:
                if st.button("🗑️ Clear Chat", key="clear_chat_top", use_container_width=True):
                    st.session_state.chat_history = []
                    st.session_state.active_spoken_turn = None
                    st.session_state.active_spoken_nonce = ""
                    st.rerun()

            st.markdown('<div class="try-label" style="margin-top:6px;">✦ Try asking &amp; Study Tools:</div>', unsafe_allow_html=True)
            chips = [
                "Summarize the document",
                "__STUDY_KEY_POINTS__",
                "__STUDY_MCQS__",
                "__BLIND_SPOT_CHECK__",
            ]
            chip_labels = [
                "Summarize",
                "✨ Key Points",
                "📝 Practice MCQs",
                "🎯 Blind Spot",
            ]
            chip_cols = st.columns([1.0, 1.1, 1.2, 1.1], gap="small")
            for idx, chip_cmd in enumerate(chips):
                with chip_cols[idx]:
                    if st.button(chip_labels[idx], key=f"chip_{idx}", use_container_width=True):
                        st.session_state.pending_question = chip_cmd

            bi_l, bi_r = st.columns([1.25, 1.0], gap="small")
            with bi_l:
                st.session_state.bilingual_mode = st.checkbox(
                    "🌐 Bilingual Card (EN + Native)",
                    value=st.session_state.get("bilingual_mode", False),
                    key="bilingual_toggle",
                )
            with bi_r:
                st.session_state.bilingual_lang = st.selectbox(
                    "Native Language",
                    ["Gujarati", "Hindi"],
                    index=0 if st.session_state.get("bilingual_lang", "Gujarati") == "Gujarati" else 1,
                    key="bilingual_lang_select",
                    label_visibility="collapsed",
                )

            mic_l, mic_m, mic_r = st.columns([0.95, 2.55, 0.85], gap="small")
            with mic_l:
                mic_lang_choice = st.selectbox(
                    "Mic Lang",
                    ["English (en-IN)", "Gujarati (gu-IN)", "Hindi (hi-IN)"],
                    key="mic_lang_select",
                    label_visibility="collapsed",
                )
                st.session_state.mic_lang = mic_lang_choice.split("(")[-1].replace(")", "").strip()

            with mic_m:
                components.html(
                    f"""
                    <div style="display:flex;align-items:center;gap:8px;background:rgba(10,18,46,0.85);border:1px solid rgba(96,165,250,0.35);border-radius:10px;padding:5px 9px;color:#e2e8f0;font-family:sans-serif;">
                        <button id="micBtn" onclick="toggleMic()" style="background:linear-gradient(90deg,#2563eb,#4f46e5);color:#fff;border:none;border-radius:7px;padding:4px 10px;cursor:pointer;font-size:11px;font-weight:700;">🎤 Speak Question</button>
                        <span id="micStatus" style="font-size:11px;color:#93c5fd;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Click mic &amp; speak ({st.session_state.mic_lang})</span>
                    </div>
                    <script>
                        let recObj = null;
                        let listening = false;
                        function toggleMic() {{
                            const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
                            const stEl = document.getElementById("micStatus");
                            const btnEl = document.getElementById("micBtn");
                            if (!SR) {{
                                if (stEl) stEl.textContent = "Speech recognition not supported in this browser.";
                                return;
                            }}
                            if (listening && recObj) {{
                                recObj.stop();
                                listening = false;
                                if (btnEl) btnEl.textContent = "🎤 Speak Question";
                                return;
                            }}
                            recObj = new SR();
                            recObj.lang = "{st.session_state.mic_lang}";
                            recObj.interimResults = false;
                            recObj.maxAlternatives = 1;
                            listening = true;
                            if (btnEl) btnEl.textContent = "⏹ Listening...";
                            if (stEl) stEl.textContent = "Listening now...";
                            recObj.onresult = (ev) => {{
                                const said = ev.results[0][0].transcript || "";
                                if (stEl) stEl.textContent = "Heard: " + said;
                                const parentDoc = window.parent.document;
                                const ta = parentDoc.querySelector('div[data-testid="stChatInput"] textarea');
                                if (ta) {{
                                    const nativeSetter = Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, "value").set;
                                    nativeSetter.call(ta, said);
                                    ta.dispatchEvent(new Event("input", {{ bubbles: true }}));
                                    ta.focus();
                                }}
                            }};
                            recObj.onerror = (e) => {{
                                if (stEl) stEl.textContent = "Mic error: " + (e.error || "try again");
                            }};
                            recObj.onend = () => {{
                                listening = false;
                                if (btnEl) btnEl.textContent = "🎤 Speak Question";
                            }};
                            recObj.start();
                        }}
                    </script>
                    """,
                    height=44,
                )

            with mic_r:
                if st.button("Ask Typed", key="ask_typed_helper_btn", use_container_width=True):
                    st.toast("Type your question below and press Enter, or click Speak Question.")

            typed_q = st.chat_input("Ask any question about the uploaded files...")
            question_to_run = st.session_state.pending_question or (typed_q.strip() if typed_q else "")
            if question_to_run:
                st.session_state.pending_question = ""
                st.session_state.scroll_to_latest = True
                run_query(question_to_run)
                st.rerun()

            now_str = datetime.now().strftime("%I:%M %p")

            if not st.session_state.chat_history:
                st.markdown(
                    f"""
                    <div class="user-bubble-row">
                        <div class="user-bubble">KinetixRAG Workspace is Ready</div>
                        <div style="width:30px; height:30px; border-radius:999px; background:linear-gradient(135deg,#38bdf8,#2563eb); display:flex; align-items:center; justify-content:center; font-size:14px;">👤</div>
                    </div>
                    <div class="user-meta-time">{now_str} ✓✓</div>
                    """,
                    unsafe_allow_html=True,
                )

                bot_col_l, bot_col_r = st.columns([0.13, 0.87], gap="small")
                with bot_col_l:
                    st.markdown(
                        """
                        <div style="margin-top:4px; display:flex; justify-content:center;">
                            <svg width="34" height="34" viewBox="0 0 64 58" fill="none" xmlns="http://www.w3.org/2000/svg">
                                <rect x="14" y="12" width="36" height="26" rx="11" fill="#1E2952" stroke="#60A5FA" stroke-width="2"/>
                                <rect x="20" y="19" width="24" height="11" rx="5.5" fill="#090F26"/>
                                <circle cx="26.5" cy="24.5" r="2.6" fill="#38BDF8"/>
                                <circle cx="37.5" cy="24.5" r="2.6" fill="#38BDF8"/>
                            </svg>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with bot_col_r:
                    st.markdown(
                        f"""
                        <div class="bot-panel-box">
                            <div class="bot-title-blue">KinetixRAG Assistant</div>
                            <div class="bot-ready-head">KinetixRAG Workspace is Ready! 🎉</div>
                            <div class="bot-ready-desc">Upload documents, check Blind Spots, compare 2 files, use Bilingual cards, listen to a 1-Min Briefing, or pin Page Proof lines into Live Reader.</div>
                            <div class="bot-ts">{now_str}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            last_idx = len(st.session_state.chat_history) - 1

            for turn_idx, turn in enumerate(st.session_state.chat_history):
                q_esc = html.escape(turn["question"])
                t_esc = html.escape(turn.get("time", now_str))
                st.markdown(
                    f"""
                    <div class="user-bubble-row">
                        <div class="user-bubble">#{turn_idx + 1}: {q_esc}</div>
                        <div style="width:30px; height:30px; border-radius:999px; background:linear-gradient(135deg,#38bdf8,#2563eb); display:flex; align-items:center; justify-content:center; font-size:14px;">👤</div>
                    </div>
                    <div class="user-meta-time">{t_esc} ✓✓</div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.container(border=True):
                    if turn_idx == last_idx:
                        st.markdown('<div id="latest-answer-anchor"></div>', unsafe_allow_html=True)
                    b_top_l, b_top_r = st.columns([3.5, 1])
                    with b_top_l:
                        st.markdown(f'<div class="bot-title-blue">KinetixRAG Assistant • Answer #{turn_idx + 1}</div>', unsafe_allow_html=True)
                    with b_top_r:
                        if st.button("🔊 Speak Answer", key=f"speak_ans_{turn_idx}", use_container_width=True):
                            st.session_state.active_spoken_turn = turn_idx
                            st.session_state.active_spoken_nonce = f"turn_{turn_idx}_{datetime.now().strftime('%H%M%S%f')}"
                            st.rerun()

                    st.markdown(turn["answer"])

                    if st.session_state.active_spoken_turn == turn_idx:
                        render_turn_audio_bar(turn_idx, turn["answer"], st.session_state.active_spoken_nonce)

                    st.markdown(f'<div class="bot-ts">{t_esc}</div>', unsafe_allow_html=True)

                if turn.get("sources"):
                    with st.expander("📍 Page Proof & Referenced Excerpts", expanded=False):
                        for s_idx, src in enumerate(turn["sources"]):
                            proof_line = src.get("proof_line") or src["text"][:160]
                            p_col1, p_col2 = st.columns([3.3, 1.0], gap="small")
                            with p_col1:
                                st.markdown(f"**{src['source']}** — *Proof:* “{proof_line}”")
                            with p_col2:
                                if st.button("🔊 Pin & Speak", key=f"pin_proof_{turn_idx}_{s_idx}", use_container_width=True):
                                    st.session_state.live_speech_parts = split_for_live_reading(proof_line, max_len=210)
                                    st.session_state.pdf_audio_lang = "English"
                                    st.session_state.pdf_audio_label = f"Page Proof ({src['source']})"
                                    st.rerun()

            if st.session_state.get("scroll_to_latest"):
                st.session_state.scroll_to_latest = False
                components.html(
                    """
                    <script>
                        try {
                            const el = window.parent.document.getElementById("latest-answer-anchor");
                            if (el) {
                                el.scrollIntoView({ behavior: "smooth", block: "start" });
                            }
                        } catch (e) {}
                    </script>
                    """,
                    height=0,
                )

elif st.session_state.active_nav == "History":
    with st.container(border=True):
        st.markdown('<div class="panel-title">🕒 Query History</div>', unsafe_allow_html=True)
        if not st.session_state.chat_history:
            st.info("No queries asked yet in this session.")
        else:
            for i, item in enumerate(st.session_state.chat_history, start=1):
                st.markdown(f"**{i}. {item['question']}** ({item.get('time', '')})")
                st.markdown(item["answer"])
                st.divider()

elif st.session_state.active_nav == "Settings":
    with st.container(border=True):
        st.markdown('<div class="panel-title">⚙️ KinetixRAG Settings</div>', unsafe_allow_html=True)
        model_opts = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "auto"]
        curr_idx = model_opts.index(st.session_state.selected_model) if st.session_state.selected_model in model_opts else 0
        st.session_state.selected_model = st.selectbox("Groq Model", model_opts, index=curr_idx)
        st.session_state.top_k_chunks = st.slider("Retrieved Chunks per Query", min_value=2, max_value=8, value=st.session_state.top_k_chunks)
        st.info("GROQ_API_KEY status: " + ("Configured" if get_groq_key() else "Not set"))
        if st.session_state.get("last_api_status"):
            st.caption(f"Last response mode: {st.session_state.last_api_status}")

else:
    with st.container(border=True):
        st.markdown('<div class="panel-title">ℹ️ About KinetixRAG</div>', unsafe_allow_html=True)
        st.write("KinetixRAG parses PDF, TXT, CSV, and JSON documents and answers questions using Groq LLMs with local fallback support.")

st.markdown(
    """
    <div class="k-bottom-bar">
        <div>Built with <span style="color:#f43f5e;">♥</span> using RAG Technology</div>
        <div><span style="color:#34d399;">●</span> &nbsp;KinetixRAG v1.0.0</div>
    </div>
    """,
    unsafe_allow_html=True,
)