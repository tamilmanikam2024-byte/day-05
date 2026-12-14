"""
Knowledge Assistant - a retrieval-augmented generation workspace built with Streamlit.

Run:
    pip install streamlit
    streamlit run app.py

Optional packages (the app detects them automatically):
    pip install pypdf python-docx          # PDF and DOCX ingestion
    pip install sentence-transformers numpy  # semantic and hybrid retrieval

Visual direction: warm ivory surfaces, deep teal actions, coral highlights,
clear status states, and a compact professional hierarchy.

INTEGRATING AN EXISTING PIPELINE
    Assign functions to CUSTOM_RETRIEVER and / or CUSTOM_GENERATOR below.
    The interface, citations, inspector and export keep working unchanged.

    CUSTOM_RETRIEVER(query: str, top_k: int) -> list[dict]
        each dict: {"text": str, "source": str, "score": float}
    CUSTOM_GENERATOR(query: str, contexts: list[str], history: list[dict]) -> str
        history items: {"role": "user" | "assistant", "content": str}
"""

from __future__ import annotations

import hashlib
import html
import importlib.util
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime

import streamlit as st

# ---------------------------------------------------------------------------
# Integration hooks (replace with your project's functions)
# ---------------------------------------------------------------------------
CUSTOM_RETRIEVER = None
CUSTOM_GENERATOR = None

APP_NAME = "Knowledge Assistant"
APP_TAGLINE = "Retrieval-augmented question answering over your documents"
NAV_ICONS = {
    "Dashboard": "⌂",
    "Assistant": "✳",
    "Knowledge base": "▤",
    "Retrieval inspector": "⌕",
    "Settings": "⚙",
}

LEXICAL = "Lexical (BM25)"
SEMANTIC = "Semantic (embeddings)"
HYBRID = "Hybrid (fusion)"

P_EXTRACTIVE = "Extractive (offline, no model)"
P_OPENAI = "OpenAI-compatible API"
P_ANTHROPIC = "Anthropic API"
P_OLLAMA = "Ollama (local)"
P_CUSTOM = "Project pipeline (custom hook)"

DEFAULT_MODELS = {
    P_OPENAI: "gpt-4o-mini",
    P_ANTHROPIC: "claude-sonnet-5-5",
    P_OLLAMA: "llama3.1",
}

STOPWORDS = set(
    "a an and are as at be by for from has have he in is it its of on or that the this to "
    "was were will with i you we they what which who how when where why do does did can "
    "could should would about into over than then so if not no".split()
)

SAMPLE_DOCUMENT = (
    "rag_overview.md",
    """# Retrieval-Augmented Generation Overview

Retrieval-augmented generation, usually shortened to RAG, combines a search component with a
language model. Instead of relying only on what the model memorised during training, the system
first retrieves passages from a document collection and then asks the model to answer using
those passages as evidence.

## Pipeline stages

Ingestion converts source files into plain text and splits the text into chunks. Chunk size is a
trade-off: small chunks are precise but may lose context, while large chunks keep context but
dilute relevance. A modest overlap between neighbouring chunks prevents answers from being cut
in half at a boundary.

Retrieval scores every chunk against the question. Lexical methods such as BM25 reward shared
vocabulary and work well for names, codes and exact phrases. Semantic methods compare embedding
vectors and work well when the question and the passage use different words for the same idea.
Hybrid retrieval fuses both rankings, which is often the most robust default.

Generation builds a prompt from the retrieved passages and the question. A good prompt instructs
the model to answer only from the supplied context, to cite passages by number, and to say so
when the context does not contain the answer.

## Evaluation

Quality should be measured in two places. Retrieval quality asks whether the correct passage
appears in the top results. Answer quality asks whether the response is faithful to the passages
and actually resolves the question. Inspecting retrieved passages directly is the fastest way to
diagnose a poor answer.
""",
)

SUGGESTED_PROMPTS = [
    "Summarise the main topics covered in the knowledge base.",
    "What are the key trade-offs when choosing a chunk size?",
    "When is lexical retrieval preferable to semantic retrieval?",
]

# ---------------------------------------------------------------------------
# Page configuration and styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="auto")

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --bg: #080509;
    --layer: #100506;
    --layer-2: #18080a;
    --border: rgba(255, 23, 31, 0.2);
    --border-strong: rgba(255, 23, 31, 0.42);
    --text: #ffffff;
    --text-2: #d0c5c5;
    --text-3: #a59292;
    --olive: #ff171f;
    --olive-hover: #ff343b;
    --olive-bg: rgba(255, 23, 31, 0.14);
    --green: #78c99a;
    --green-bg: rgba(83, 171, 119, 0.14);
    --red: #ff8f9b;
    --red-bg: rgba(203, 72, 96, 0.14);
    --yellow: #ff171f;
    --yellow-bg: rgba(255, 23, 31, 0.13);
    --header: #100506;
}

.stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, button, input, textarea,
[data-testid="stSidebar"] p, [data-testid="stCaptionContainer"], [data-baseweb="select"] {
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.25rem; padding-bottom: 6rem; max-width: 1180px; }

/* Header bar */
.ka-header {
    background: var(--header); color: var(--text); padding: 1.1rem 1.35rem;
    display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
    border: 1px solid var(--border); border-left: 4px solid var(--olive);
    border-bottom: 2px solid var(--yellow); margin-bottom: 1rem; flex-wrap: wrap;
}
.ka-title { font-size: 1.5rem; font-weight: 600; letter-spacing: 0; line-height: 1.2; }
.ka-sub { font-size: 0.875rem; color: var(--text-3); margin-top: 0.25rem; font-weight: 400; }
.ka-tags { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.ka-tag {
    font-size: 0.75rem; padding: 0.25rem 0.55rem; border-radius: 2px; font-weight: 500;
    background: #f1eee4; color: var(--text-2); white-space: nowrap;
}
.ka-tag.ok { background: var(--green-bg); color: #3e5935; }
.ka-tag.warn { background: var(--yellow-bg); color: #5e4b00; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--layer); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.ka-section {
    font-size: 0.6875rem; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 600;
    color: var(--text-3); margin: 1.25rem 0 0.5rem 0; padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
}
.ka-brand { font-size: 1rem; font-weight: 600; color: var(--text); }
.ka-brand-sub { font-size: 0.75rem; color: var(--text-3); margin-bottom: 0.25rem; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 3px; font-weight: 500; font-size: 0.875rem; min-height: 2.5rem;
    border: 1px solid var(--olive); color: var(--olive); background: transparent; box-shadow: none;
    transition: background 0.11s ease, color 0.11s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--olive-bg); border-color: var(--olive-hover); color: var(--olive-hover);
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--olive); color: #fff; border-color: var(--olive);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: var(--olive-hover); color: #fff;
}
.stButton > button:disabled { background: #c6c6c6; color: #8d8d8d; border-color: #c6c6c6; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
    outline: 2px solid var(--olive); outline-offset: 1px;
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button { width: 100%; }

/* Inputs */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], textarea {
    border-radius: 0 !important; background: var(--layer-2) !important;
}
[data-baseweb="input"] { border-bottom: 1px solid var(--border-strong) !important; border-top: 0; border-left: 0; border-right: 0; }
[data-testid="stFileUploaderDropzone"] {
    border-radius: 0; border: 1px dashed var(--border-strong); background: var(--layer-2);
}
[data-testid="stFileUploaderDropzone"] button { width: auto; }
[data-testid="stWidgetLabel"] p { font-size: 0.75rem; color: var(--text-2); font-weight: 400; }

/* Navigation (radio styled as tabs) */
.st-key-nav div[role="radiogroup"] {
    gap: 0; border-bottom: 1px solid var(--border-strong); margin-bottom: 1rem; flex-wrap: wrap;
}
.st-key-nav div[role="radiogroup"] label { margin: 0; padding: 0.75rem 1.25rem; cursor: pointer; border-bottom: 2px solid transparent; }
.st-key-nav div[role="radiogroup"] label > div:first-child { display: none; }
.st-key-nav div[role="radiogroup"] label p { font-size: 0.875rem; color: var(--text-2); font-weight: 400; }
.st-key-nav div[role="radiogroup"] label:hover { background: #f0eee5; }
.st-key-nav div[role="radiogroup"] label:has(input:checked) { border-bottom: 2px solid var(--olive); background: var(--layer); }
.st-key-nav div[role="radiogroup"] label:has(input:checked) p { color: var(--text); font-weight: 600; }

/* Chat */
[data-testid="stChatMessage"] {
    background: var(--layer); border: 1px solid var(--border); border-radius: 3px;
    padding: 1rem 1.25rem; margin-bottom: 0.75rem;
}
[data-testid="stChatMessage"]:has(.ka-role-user) { background: #fbf7e9; border-left: 3px solid var(--yellow); }
[data-testid^="stChatMessageAvatar"] { display: none; }
.ka-role {
    font-size: 0.6875rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600;
    color: var(--text-3); margin-bottom: 0.35rem;
}
[data-testid="stChatInput"] {
    background: #ffffff !important; border: 1px solid #e0e0e0 !important;
    border-radius: 10px !important; box-shadow: none;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #d3b04e !important;
    box-shadow: 0 0 0 2px rgba(211, 176, 78, 0.16);
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:focus {
    background: #ffffff !important; color: #222222 !important;
    -webkit-text-fill-color: #222222; caret-color: #222222;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #888888 !important; opacity: 1;
}
[data-testid="stChatInput"] button {
    background: #f3e8bf !important; color: #454332 !important;
    border: 1px solid #e7d99f !important; border-radius: 7px !important;
}
[data-testid="stChatInput"] button:hover {
    background: #ead99a !important; border-color: #d8c575 !important;
}
[data-testid="stChatInput"] button:focus-visible {
    outline: 2px solid #d3b04e; outline-offset: 2px;
}
[data-testid="stBottom"] > div { background: var(--bg); }

/* Meta line */
.ka-meta { font-size: 0.75rem; color: var(--text-3); margin-top: 0.75rem; padding-top: 0.5rem; border-top: 1px solid var(--border); }
.ka-meta span { margin-right: 1.25rem; }

/* Source cards */
.ka-source { background: var(--layer); border: 1px solid var(--border); border-radius: 3px; margin-bottom: 0.6rem; }
.ka-source-head {
    display: flex; align-items: center; gap: 0.75rem; padding: 0.55rem 0.8rem;
    border-bottom: 1px solid var(--border); background: #faf8f1;
}
.ka-badge {
    background: var(--olive); color: #fff; font-size: 0.75rem; font-weight: 600;
    min-width: 1.5rem; height: 1.5rem; display: inline-flex; align-items: center; justify-content: center;
}
.ka-source-name { font-size: 0.8125rem; font-weight: 600; color: var(--text); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ka-source-pos { font-size: 0.75rem; color: var(--text-3); font-family: 'IBM Plex Mono', monospace; }
.ka-bar { width: 96px; height: 4px; background: var(--border); }
.ka-bar > div { height: 100%; background: var(--olive); }
.ka-pct { font-size: 0.75rem; color: var(--text-2); font-family: 'IBM Plex Mono', monospace; min-width: 2.6rem; text-align: right; }
.ka-source-body { padding: 0.7rem 0.8rem; font-size: 0.8125rem; line-height: 1.55; color: var(--text-2); white-space: pre-wrap; }
.ka-source-body mark { background: #f3e5b7; color: var(--text); padding: 0 1px; }

/* Stat cards */
.ka-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.65rem; margin-bottom: 1.25rem; }
.ka-stat { background: var(--layer); border: 1px solid var(--border); border-radius: 3px; padding: 1rem 1.1rem; }
.ka-stat-label { font-size: 0.75rem; color: var(--text-3); }
.ka-stat-value { font-size: 1.75rem; font-weight: 300; color: var(--text); line-height: 1.3; }

/* Notices and empty states */
.ka-notice { padding: 0.8rem 1rem; font-size: 0.875rem; border-left: 3px solid var(--olive); background: var(--olive-bg); color: var(--text); margin-bottom: 0.75rem; }
.ka-notice.ok { border-left-color: var(--green); background: var(--green-bg); }
.ka-notice.err { border-left-color: var(--red); background: var(--red-bg); }
.ka-notice.warn { border-left-color: var(--yellow); background: var(--yellow-bg); }
.ka-empty { background: var(--layer); border: 1px solid var(--border); border-left: 3px solid var(--yellow); border-radius: 3px; padding: 1.6rem 1.75rem 1.1rem; margin-bottom: 1rem; }
.ka-empty h3 { font-size: 1.25rem; font-weight: 400; margin: 0 0 0.5rem 0; color: var(--text); }
.ka-empty p { color: var(--text-2); font-size: 0.875rem; margin: 0 0 0.5rem 0; max-width: 44rem; }
.ka-h { font-size: 1.125rem; font-weight: 500; color: var(--text); margin: 0.25rem 0 0.75rem 0; }

/* Expanders, tables */
[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 3px; background: var(--layer); }
[data-testid="stExpander"] summary p { font-size: 0.8125rem; font-weight: 500; }
[data-testid="stDataFrame"] { border: 1px solid var(--border); }

/* Crimson anime-inspired dashboard layer */
.stApp {
    background: radial-gradient(ellipse at 56% -18%, rgba(139, 0, 11, 0.22), transparent 44%), var(--bg);
    color: var(--text);
}
.block-container { max-width: 1360px; padding-top: 1.4rem; padding-bottom: 5rem; }
[data-testid="stHeader"] { background: rgba(8, 5, 9, 0.72); }
[data-testid="stSidebar"] { background: #100506; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .block-container { padding: 1.2rem 1rem 2rem; }
.ka-header {
    background: rgba(16, 5, 6, 0.86); color: var(--text); padding: 1rem 1.2rem;
    border: 1px solid var(--border); border-left: 2px solid var(--olive);
    border-bottom: 1px solid var(--border); border-radius: 12px; margin-bottom: 1rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.12);
}
.ka-title { font-size: 1.1rem; font-weight: 600; }
.ka-sub { color: var(--text-2); }
.ka-tag { background: rgba(255,255,255,0.045); color: var(--text-2); border: 1px solid var(--border); border-radius: 999px; }
.ka-tag.ok { background: rgba(255,23,31,0.1); color: #ff8e93; border-color: rgba(255,23,31,0.3); }
.ka-tag.warn { background: rgba(139,0,11,0.22); color: #ff8e93; border-color: var(--border); }
.ka-brand { color: var(--text); font-size: 1.05rem; }
.ka-brand-sub, .ka-section { color: var(--text-3); }
.ka-section { border-color: var(--border); }
.ka-brand-row { display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.55rem; }
.ka-brand-mark {
    flex: 0 0 2.45rem; height: 2.45rem; display: grid; place-items: center;
    border: 1px solid rgba(255,23,31,0.48); border-radius: 11px;
    color: #fff; background: linear-gradient(145deg, #ff171f, #8b000b);
    box-shadow: 0 0 22px rgba(255,23,31,0.3); font-size: 1.05rem;
}
.ka-header-brand { display: flex; align-items: center; gap: 0.75rem; }
.ka-header-mark {
    flex: 0 0 2.3rem; height: 2.3rem; display: grid; place-items: center;
    border: 1px solid rgba(255,23,31,0.4); border-radius: 10px;
    color: #fff; background: linear-gradient(145deg, #ff171f, #8b000b);
    box-shadow: 0 0 18px rgba(255,23,31,0.24); font-size: 1rem;
}
.ka-h { color: var(--text); font-weight: 600; }
.stButton > button, .stDownloadButton > button {
    border: 1px solid var(--border-strong); border-radius: 8px; color: var(--text);
    background: rgba(255,255,255,0.035); min-height: 2.35rem;
    transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: rgba(255,23,31,0.6); color: var(--text); background: var(--olive-bg);
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    color: #fff; background: linear-gradient(135deg, #8b000b, #ff171f);
    border-color: transparent; box-shadow: 0 5px 18px rgba(255,23,31,0.28);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    color: #fff; background: #ff343b; transform: translateY(-1px);
}
.stButton > button:disabled { background: #18080a; color: #8e7778; border-color: var(--border); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
    outline: 2px solid var(--yellow); outline-offset: 2px;
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button { width: 100%; }
[data-baseweb="input"] > div, [data-baseweb="textarea"], [data-baseweb="select"] > div,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    background: #100506 !important; color: var(--text) !important;
    border-color: var(--border) !important; border-radius: 8px !important;
}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], textarea {
    color: var(--text) !important; border-radius: 8px !important;
}
[data-baseweb="select"] *, [data-baseweb="popover"] *, [role="listbox"] * { color: var(--text); }
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
    background: #18080a !important; border: 1px solid var(--border) !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--olive-bg) !important; }
[data-testid="stWidgetLabel"] p { color: var(--text-2); }
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,23,31,0.055); border: 1px solid rgba(255,23,31,0.55); border-radius: 10px;
    box-shadow: 0 0 18px rgba(255,23,31,0.08);
}
[data-testid="stFileUploaderDropzone"] button { width: auto; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background: var(--yellow); border-color: var(--yellow); }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: var(--olive); }
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] {
    gap: 0.2rem; border: 0; margin: 0 0 1.4rem; flex-direction: column;
}
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label {
    display: flex; align-items: center; gap: 0.7rem; width: 100%; margin: 0;
    padding: 0.62rem 0.75rem; border: 1px solid transparent; border-radius: 8px;
}
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label p { color: var(--text-2); font-size: 0.875rem; }
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label:hover { background: rgba(255,255,255,0.04); }
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label:has(input:checked) {
    background: rgba(255,23,31,0.16); border-color: rgba(255,23,31,0.38);
}
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label:has(input:checked)::before,
[data-testid="stSidebar"] .st-key-nav div[role="radiogroup"] label:has(input:checked) p { color: #ffffff; }
[data-testid="stChatMessage"] {
    background: #100506; border: 1px solid var(--border); border-radius: 14px;
    padding: 1.1rem 1.25rem; margin-bottom: 0.8rem;
}
[data-testid="stChatMessage"]:has(.ka-role-user) {
    background: linear-gradient(135deg, rgba(139,0,11,0.28), rgba(16,5,6,0.94));
    border: 1px solid rgba(255,23,31,0.3);
}
.ka-role { color: var(--text-3); }
[data-testid="stChatInput"] {
    background: #100506 !important; border: 1px solid rgba(255,23,31,0.3) !important;
    border-radius: 16px !important; box-shadow: 0 16px 48px rgba(0,0,0,0.25);
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #ff171f !important; box-shadow: 0 0 0 3px rgba(255,23,31,0.18), 0 16px 48px rgba(0,0,0,0.25);
}
[data-testid="stChatInput"] textarea, [data-testid="stChatInput"] textarea:focus {
    background: transparent !important; color: var(--text) !important;
    -webkit-text-fill-color: var(--text); caret-color: var(--yellow);
}
[data-testid="stChatInput"] textarea::placeholder { color: #a59292 !important; opacity: 1; }
[data-testid="stChatInput"] button {
    background: #ff171f !important; color: #fff !important; border: 0 !important;
    border-radius: 10px !important; transition: background 0.16s ease, transform 0.16s ease;
}
[data-testid="stChatInput"] button:hover { background: var(--olive-hover) !important; transform: translateY(-1px); }
[data-testid="stBottom"] > div { background: linear-gradient(180deg, transparent, var(--bg) 35%); }
.ka-empty {
    background: linear-gradient(145deg, rgba(139,0,11,0.18), rgba(16,5,6,0.94) 48%);
    border: 1px solid var(--border); border-left: 2px solid var(--yellow); border-radius: 16px;
    padding: 2rem; margin-bottom: 1rem;
}
.ka-empty h3 { color: var(--text); font-size: 1.2rem; font-weight: 600; }
.ka-empty p { color: var(--text-2); }
.ka-dashboard-empty { min-height: 9.5rem; text-align: center; }
.ka-dashboard-empty p { margin-left: auto; margin-right: auto; }
.ka-dashboard-empty .ka-folder-icon { display: flex; margin: 0 auto 0.8rem; }
.ka-stats { gap: 0.75rem; }
.ka-stat {
    background: linear-gradient(145deg, rgba(32,8,11,0.96), rgba(16,5,6,0.96));
    border: 1px solid var(--border); border-radius: 12px; padding: 1.1rem 1.2rem;
}
.ka-stat-label { color: var(--text-2); }
.ka-stat-value { color: var(--text); font-size: 1.55rem; font-weight: 600; }
.ka-source { background: #100506; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
.ka-source-head { background: #18080a; border-color: var(--border); }
.ka-source-name, .ka-source-body { color: var(--text); }
.ka-source-pos, .ka-pct { color: var(--text-2); }
.ka-badge { background: var(--olive); border-radius: 6px; }
.ka-bar { background: rgba(255,255,255,0.08); border-radius: 99px; overflow: hidden; }
.ka-bar > div { background: linear-gradient(90deg, var(--olive), var(--yellow)); }
.ka-source-body mark { background: rgba(255,23,31,0.3); color: var(--text); }
.ka-meta { color: var(--text-3); border-color: var(--border); }
.ka-notice { color: var(--text); background: rgba(255,23,31,0.14); border-left-color: var(--yellow); }
.ka-notice.ok { background: var(--green-bg); border-left-color: var(--green); }
.ka-notice.err { background: var(--red-bg); border-left-color: var(--red); }
.ka-notice.warn { background: var(--yellow-bg); border-left-color: var(--yellow); }
[data-testid="stExpander"] { background: #100506; border-color: var(--border); border-radius: 10px; }
[data-testid="stExpander"] summary p { color: var(--text); }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
[data-testid="stDataFrame"] iframe { color-scheme: dark; }
[data-testid="stStatus"] { background: #100506; border: 1px solid var(--border); border-radius: 10px; }
.ka-hero { padding: 1.6rem 0 1.25rem; }
.ka-eyebrow { color: #ff171f; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }
.ka-hero h1 { color: var(--text); font-size: 2rem; line-height: 1.2; margin: 0.5rem 0; font-weight: 600; }
.ka-hero p { color: var(--text-2); max-width: 42rem; margin: 0; }
.ka-hero-feature {
    display: grid; grid-template-columns: minmax(0, 1fr);
    gap: 1rem; padding: 1rem; margin: 0 0 1.4rem;
    border: 1px solid rgba(255,23,31,0.28); border-radius: 18px; overflow: hidden;
    background: linear-gradient(115deg, rgba(16,5,6,0.98), rgba(8,5,9,0.97) 53%, rgba(28,5,8,0.96));
    box-shadow: 0 18px 50px rgba(0,0,0,0.24), inset 0 1px rgba(255,255,255,0.025);
}
.ka-hero-copy { display: flex; flex-direction: column; justify-content: center; padding: 1.6rem 1.7rem; }
.ka-hero-feature h1 { font-size: 2.45rem; line-height: 1.12; max-width: 12ch; margin: 0.75rem 0; }
.ka-hero-feature p { max-width: 30rem; line-height: 1.65; }
.ka-hero-foot { display: flex; align-items: center; gap: 0.55rem; margin-top: 1.5rem; color: var(--text-3); font-size: 0.8rem; }
.ka-live-dot { width: 7px; height: 7px; display: inline-block; border-radius: 50%; background: #e85a62; box-shadow: 0 0 12px rgba(232,90,98,0.55); }
.ka-chat-welcome { text-align: center; padding: 3rem 1rem 1.5rem; }
.ka-chat-welcome h1 { color: var(--text); font-size: 1.8rem; font-weight: 600; margin: 0 0 0.5rem; }
.ka-chat-welcome p { color: var(--text-2); }
.ka-doc-card {
    background: linear-gradient(145deg, #18080a, #100506); border: 1px solid var(--border);
    border-radius: 12px; padding: 1rem 1.1rem; min-height: 9.5rem; margin: 0.35rem 0 0.5rem;
}
.ka-doc-top { display: flex; justify-content: space-between; gap: 0.5rem; align-items: flex-start; }
.ka-doc-name { color: var(--text); font-weight: 600; overflow-wrap: anywhere; }
.ka-doc-type, .ka-doc-meta { color: var(--text-3); font-size: 0.76rem; }
.ka-doc-status { color: #ff8e93; font-size: 0.74rem; white-space: nowrap; }
.ka-doc-progress { height: 4px; background: rgba(255,255,255,0.07); border-radius: 99px; margin: 0.8rem 0 0.55rem; overflow: hidden; }
.ka-doc-progress > span { display: block; width: 100%; height: 100%; background: linear-gradient(90deg, #8b000b, #ff171f); }
.ka-highlight { color: #ff171f; text-shadow: 0 0 24px rgba(255, 23, 31, 0.3); }
.ka-stat {
    position: relative; overflow: hidden;
    box-shadow: 0 10px 28px rgba(0,0,0,0.16), inset 0 1px rgba(255,255,255,0.025);
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}
.ka-stat:hover {
    transform: translateY(-3px); border-color: rgba(255,23,31,0.48);
    box-shadow: 0 16px 35px rgba(0,0,0,0.24), 0 0 24px rgba(255,23,31,0.12);
}
.ka-stat-top { display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
.ka-stat-icon {
    width: 2.35rem; height: 2.35rem; display: grid; place-items: center;
    border: 1px solid rgba(255,23,31,0.28); border-radius: 10px;
    color: #ff171f; background: rgba(255,23,31,0.13); font-size: 1.1rem;
    box-shadow: inset 0 0 16px rgba(255,23,31,0.12), 0 0 18px rgba(255,23,31,0.1);
}
.ka-stat-value { margin-top: 0.5rem; }
.ka-action-card {
    min-height: 9.5rem; display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    padding: 1.2rem 4.7rem 1.2rem 1.2rem; border: 1px solid var(--border); border-radius: 14px;
    background: linear-gradient(145deg, rgba(139,0,11,0.2), rgba(16,5,6,0.95) 52%);
    box-shadow: 0 12px 32px rgba(0,0,0,0.18);
}
.ka-action-card h3 { margin: 0 0 0.4rem; color: var(--text); font-size: 1.05rem; font-weight: 600; }
.ka-action-card p { margin: 0; color: var(--text-2); font-size: 0.84rem; line-height: 1.55; }
.ka-chat-icon { display: block; width: 1.8rem; height: 1.8rem; margin-bottom: 0.65rem; }
.ka-folder-icon {
    display: inline-flex; width: 2.65rem; height: 2.65rem; align-items: center; justify-content: center;
    margin-bottom: 0.8rem; border: 1px solid rgba(255,23,31,0.25); border-radius: 10px;
    color: #ff171f; background: rgba(255,23,31,0.14); font-size: 1.2rem;
}
.st-key-dashboard_assistant button {
    width: 2.8rem; height: 2.8rem; min-height: 2.8rem; padding: 0; border-radius: 50%;
    font-size: 1.15rem; box-shadow: 0 0 22px rgba(255,23,31,0.3);
}
.st-key-dashboard_action { position: relative; }
.st-key-dashboard_action .st-key-dashboard_assistant {
    position: absolute; top: 50%; right: 1.2rem; z-index: 1; margin: 0;
    transform: translateY(-50%);
}
.st-key-dashboard_view_all button { min-height: 2rem; padding: 0.25rem 0.7rem; font-size: 0.78rem; }
.ka-weather-card {
    margin-top: 1.4rem; padding: 0.85rem; border: 1px solid var(--border); border-radius: 11px;
    background: linear-gradient(145deg, rgba(139,0,11,0.16), rgba(16,5,6,0.92));
}
.ka-weather-eyebrow { color: var(--text-3); font-size: 0.65rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; }
.ka-weather-main { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; margin-top: 0.45rem; }
.ka-weather-temp { color: var(--text); font-size: 1.25rem; font-weight: 600; }
.ka-weather-condition { color: var(--text-2); font-size: 0.76rem; }
.ka-weather-place { margin-top: 0.3rem; color: var(--text-3); font-size: 0.7rem; }
.st-key-dashboard_view_all { display: flex; justify-content: flex-end; }
.ka-inspector-table-wrap { width: 100%; overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
.ka-inspector-table { width: 100%; border-collapse: collapse; min-width: 640px; background: #100506; }
.ka-inspector-table th, .ka-inspector-table td {
    padding: 0.75rem 0.8rem; border-bottom: 1px solid var(--border); text-align: left;
    color: var(--text-2); font-size: 0.78rem; white-space: nowrap;
}
.ka-inspector-table th { color: var(--text-3); background: #18080a; font-weight: 600; }
.ka-inspector-table td:first-child, .ka-inspector-table td:nth-child(4),
.ka-inspector-table td:nth-child(5), .ka-inspector-table td:nth-child(6),
.ka-inspector-table td:nth-child(7) { font-family: 'IBM Plex Mono', monospace; }
.ka-inspector-table tbody tr:last-child td { border-bottom: 0; }
.ka-inspector-table tbody tr:hover td { background: rgba(255,23,31,0.08); color: var(--text); }
@media (max-width: 760px) {
    .block-container { padding: 1rem 1rem 4rem; }
    .ka-header { align-items: flex-start; }
    .ka-tags { width: 100%; }
    .ka-hero { padding-top: 1rem; }
    .ka-hero h1 { font-size: 1.65rem; }
    .ka-hero-feature { grid-template-columns: minmax(0, 1fr); gap: 0.75rem; padding: 0.75rem; }
    .ka-hero-copy { padding: 1.2rem 1rem 0.8rem; }
    .ka-hero-feature h1 { font-size: 1.9rem; }
    .ka-chat-welcome { padding: 2rem 0.5rem 1rem; }
    .ka-action-card { min-height: 8rem; padding: 1rem; }
}

:root {
    --bg: #F3EEE8;
    --layer: rgba(255, 255, 255, 0.72);
    --layer-2: rgba(255, 255, 255, 0.84);
    --border: #DED6CD;
    --border-strong: #C8BFB5;
    --text: #292724;
    --text-2: #625E59;
    --text-3: #817A73;
    --olive: #17645F;
    --olive-hover: #12534F;
    --olive-bg: rgba(23, 100, 95, 0.1);
    --green: #17645F;
    --green-bg: rgba(23, 100, 95, 0.1);
    --red: #FF6845;
    --red-bg: rgba(255, 104, 69, 0.1);
    --yellow: #FF6845;
    --yellow-bg: rgba(255, 104, 69, 0.1);
    --header: rgba(255, 255, 255, 0.76);
}
html, body, .stApp {
    background: #F3EEE8 !important;
    color: #292724 !important;
    font-family: Inter, "Segoe UI", sans-serif !important;
}
.stApp { background-image: none !important; }
.block-container { max-width: 1440px; padding: 4rem 2rem 4rem; }
[data-testid="stHeader"] { background: rgba(243, 238, 232, 0.9); }
[data-testid="stBottom"] > div { background: linear-gradient(180deg, transparent, #F3EEE8 35%); }
.stMarkdown, .stMarkdown p, .stMarkdown li, label, button, input, textarea,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p,
[data-baseweb="select"], [data-testid="stSidebar"] p {
    color: #292724;
    font-family: Inter, "Segoe UI", sans-serif !important;
}
h1, h2, h3, h4 { color: #292724; letter-spacing: -0.02em; }
a { color: #17645F; }
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.64) !important;
    border-right: 1px solid #DED6CD !important;
    box-shadow: 8px 0 28px rgba(62, 47, 37, 0.045);
    backdrop-filter: blur(14px);
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.15rem 2rem; }
.ka-brand { color: #292724 !important; font-size: 1.12rem; font-weight: 650; }
.ka-brand-sub { color: #817A73 !important; font-size: 0.85rem; }
.ka-brand-mark, .ka-header-mark {
    color: #17645F;
    background: rgba(23, 100, 95, 0.1);
    border: 1px solid rgba(23, 100, 95, 0.2);
    box-shadow: inset 0 1px rgba(255,255,255,0.8), 0 4px 12px rgba(23,100,95,0.08);
}
.ka-section {
    color: #625E59 !important;
    font-size: 0.9rem;
    letter-spacing: 0.045em;
    border-bottom-color: #DED6CD !important;
}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: 0.3rem; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    display: flex;
    align-items: center;
    width: 100%;
    border-radius: 10px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    background: transparent !important;
    padding: 0.72rem 0.8rem;
    transition: background 0.16s ease, color 0.16s ease;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div { background: transparent !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {
    color: #4F4B46;
    font-size: 1rem;
    font-weight: 500;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: rgba(23,100,95,0.06) !important; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] {
    background: rgba(23,100,95,0.1) !important;
    border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] > [data-testid="stRadioOption"] {
    background: transparent !important;
    border-left: 3px solid #17645F !important;
}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] [data-testid="stRadioOption"] p {
    color: #17645F !important;
    font-weight: 600;
}
.ka-header {
    align-items: center;
    background: rgba(255,255,255,0.72);
    border: 1px solid #DED6CD;
    border-radius: 16px;
    box-shadow: 0 8px 24px rgba(62,47,37,0.06), inset 0 1px rgba(255,255,255,0.85);
    backdrop-filter: blur(12px);
}
.ka-title { color: #292724; font-size: 1.12rem; font-weight: 650; }
.ka-sub { color: #817A73; }
.ka-tag {
    color: #625E59;
    background: rgba(243,238,232,0.7);
    border: 1px solid #DED6CD;
    border-radius: 999px;
}
.ka-tag.ok { color: #17645F; background: rgba(23,100,95,0.08); border-color: rgba(23,100,95,0.2); }
.ka-tag.warn { color: #A8472E; background: rgba(255,104,69,0.1); border-color: rgba(255,104,69,0.24); }
.ka-hero-feature {
    border: 1px solid #DED6CD;
    border-radius: 20px;
    background: rgba(255,255,255,0.58);
    box-shadow: 0 12px 30px rgba(62,47,37,0.07), inset 0 1px rgba(255,255,255,0.82);
    backdrop-filter: blur(10px);
}
.ka-hero-copy { padding: 1.8rem 2rem; }
.ka-eyebrow { color: #17645F; font-size: 0.78rem; letter-spacing: 0.1em; }
.ka-hero-feature h1 { color: #292724; font-size: clamp(2.15rem, 3vw, 2.5rem); font-weight: 700; }
.ka-hero-feature p { color: #625E59; font-size: 1rem; line-height: 1.65; }
.ka-highlight { color: #FF6845; text-shadow: none; }
.ka-stats { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.9rem; }
.ka-stat {
    padding: 1.15rem 1.25rem;
    border: 1px solid #DED6CD;
    border-radius: 14px;
    background: rgba(255,255,255,0.72);
    box-shadow: 0 6px 18px rgba(62,47,37,0.055), inset 0 1px rgba(255,255,255,0.85);
    backdrop-filter: blur(10px);
}
.ka-stat:hover {
    transform: translateY(-2px);
    border-color: rgba(23,100,95,0.3);
    box-shadow: 0 10px 24px rgba(62,47,37,0.08);
}
.ka-stat-label { color: #625E59; font-size: 0.9rem; }
.ka-stat-value { color: #17645F; font-size: 1.65rem; font-weight: 650; }
.ka-stat-icon {
    color: #17645F;
    background: rgba(23,100,95,0.08);
    border: 1px solid rgba(23,100,95,0.16);
    box-shadow: inset 0 1px rgba(255,255,255,0.8);
}
.ka-h { color: #292724; font-size: 1.18rem; font-weight: 650; }
.ka-empty, .ka-action-card, .ka-doc-card, .ka-source, .ka-inspector-table-wrap {
    color: #292724;
    background: rgba(255,255,255,0.72);
    border: 1px solid #DED6CD;
    border-radius: 15px;
    box-shadow: 0 7px 20px rgba(62,47,37,0.055), inset 0 1px rgba(255,255,255,0.82);
    backdrop-filter: blur(10px);
}
.ka-empty { border-left: 3px solid #FF6845; }
.ka-empty h3, .ka-action-card h3, .ka-doc-name { color: #292724; }
.ka-empty p, .ka-action-card p, .ka-doc-meta, .ka-doc-type { color: #625E59; }
.ka-dashboard-empty { min-height: 10rem; }
.ka-action-card {
    min-height: 10rem;
    background: rgba(255,255,255,0.75);
    padding: 1.2rem 4.7rem 1.2rem 1.2rem;
}
.ka-doc-card { background: rgba(255,255,255,0.78); }
.ka-doc-status { color: #17645F; }
.ka-doc-progress { background: rgba(23,100,95,0.12); }
.ka-doc-progress > span { background: #17645F; }
.ka-folder-icon { color: #FF6845; background: rgba(255,104,69,0.08); border-color: rgba(255,104,69,0.2); }
.ka-weather-card {
    background: rgba(255,255,255,0.72);
    border-color: #DED6CD;
    box-shadow: 0 6px 18px rgba(62,47,37,0.05), inset 0 1px rgba(255,255,255,0.85);
}
.ka-weather-eyebrow, .ka-weather-place { color: #817A73; }
.ka-weather-temp { color: #17645F; }
.ka-weather-condition { color: #625E59; }
.ka-source { overflow: hidden; }
.ka-source-head { background: rgba(23,100,95,0.06); border-color: #DED6CD; }
.ka-source-name, .ka-source-body { color: #292724; }
.ka-source-pos, .ka-pct { color: #625E59; }
.ka-badge { background: #17645F; }
.ka-bar { background: rgba(23,100,95,0.12); }
.ka-bar > div { background: #FF6845; }
.ka-source-body mark { color: #292724; background: rgba(255,104,69,0.18); }
.ka-notice { color: #292724; background: rgba(23,100,95,0.08); border-left-color: #17645F; }
.ka-notice.ok { color: #17645F; background: rgba(23,100,95,0.08); border-left-color: #17645F; }
.ka-notice.err, .ka-notice.warn { color: #A8472E; background: rgba(255,104,69,0.1); border-left-color: #FF6845; }
.stButton > button, .stDownloadButton > button {
    color: #17645F;
    background: rgba(255,255,255,0.56);
    border: 1px solid rgba(23,100,95,0.24);
    border-radius: 10px;
    box-shadow: 0 3px 10px rgba(62,47,37,0.04);
    transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease, box-shadow 0.16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    color: #12534F;
    background: rgba(23,100,95,0.08);
    border-color: rgba(23,100,95,0.38);
    box-shadow: 0 5px 14px rgba(62,47,37,0.07);
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    color: #fff;
    background: #17645F;
    border-color: #17645F;
    box-shadow: 0 5px 12px rgba(23,100,95,0.16);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    color: #fff;
    background: #12534F;
    border-color: #12534F;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
    outline: 2px solid #FF6845;
    outline-offset: 2px;
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.58);
    border: 1px dashed rgba(23,100,95,0.35);
    border-radius: 12px;
    box-shadow: inset 0 1px rgba(255,255,255,0.8);
}
[data-baseweb="input"] > div, [data-baseweb="textarea"], [data-baseweb="select"] > div,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-baseweb="input"], textarea {
    color: #292724 !important;
    background: rgba(255,255,255,0.78) !important;
    border-color: #DED6CD !important;
    border-radius: 10px !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
    background: #fff !important;
    border: 1px solid #DED6CD !important;
    box-shadow: 0 8px 24px rgba(62,47,37,0.1);
}
[data-baseweb="popover"] *, [role="listbox"] * { color: #292724 !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: rgba(23,100,95,0.08) !important; }
[data-testid="stChatMessage"] {
    color: #292724;
    background: rgba(255,255,255,0.82);
    border: 1px solid #DED6CD;
    border-radius: 14px;
    box-shadow: 0 5px 16px rgba(62,47,37,0.05);
}
[data-testid="stChatMessage"]:has(.ka-role-user) {
    background: rgba(23,100,95,0.08);
    border: 1px solid rgba(23,100,95,0.22);
    border-left: 3px solid #17645F;
}
.ka-role { color: #817A73; }
.ka-role-user { color: #17645F; }
[data-testid="stChatInput"] {
    background: rgba(255,255,255,0.88) !important;
    border: 1px solid #DED6CD !important;
    border-radius: 14px !important;
    box-shadow: 0 6px 18px rgba(62,47,37,0.07);
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(23,100,95,0.5) !important;
    box-shadow: 0 0 0 3px rgba(23,100,95,0.08), 0 6px 18px rgba(62,47,37,0.07);
}
[data-testid="stChatInput"] textarea, [data-testid="stChatInput"] textarea:focus {
    color: #292724 !important;
    -webkit-text-fill-color: #292724;
    caret-color: #17645F;
}
[data-testid="stChatInput"] textarea::placeholder { color: #817A73 !important; }
[data-testid="stChatInput"] button {
    color: #fff !important;
    background: #FF6845 !important;
    border: 0 !important;
    border-radius: 10px !important;
}
[data-testid="stChatInput"] button:hover { background: #E95A3A !important; }
[data-testid="stExpander"], [data-testid="stStatus"] {
    color: #292724;
    background: rgba(255,255,255,0.72);
    border: 1px solid #DED6CD;
    border-radius: 12px;
}
[data-testid="stExpander"] summary p { color: #292724; }
[data-testid="stDataFrame"] { border: 1px solid #DED6CD; border-radius: 12px; }
[data-testid="stDataFrame"] iframe { color-scheme: light; }
.ka-inspector-table { background: rgba(255,255,255,0.82); }
.ka-inspector-table th { color: #625E59; background: rgba(23,100,95,0.06); }
.ka-inspector-table td { color: #292724; border-color: #DED6CD; }
.ka-inspector-table tbody tr:hover td { background: rgba(23,100,95,0.06); color: #292724; }
.ka-chat-icon svg path { stroke: #17645F; }
.ka-chat-icon svg path + path { stroke: #FF6845; }
.st-key-dashboard_assistant button { background: #17645F; }
.st-key-dashboard_assistant button:hover { background: #12534F; }
@media (max-width: 1150px) {
    .ka-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
    .block-container { padding: 3.5rem 1rem 3rem; }
    .ka-header { align-items: flex-start; }
    .ka-tags { width: 100%; }
    .ka-hero-copy { padding: 1.3rem 1.1rem; }
    .ka-hero-feature h1 { font-size: 2rem; }
}
@media (min-width: 1200px) {
    [data-testid="stSidebar"] { width: 19rem !important; min-width: 19rem !important; }
}
</style>
"""
st.markdown(STYLES, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "docs": {},  # doc_id -> {name, text, chars, words, n_chunks, added}
        "chunks": [],  # list of chunk dicts
        "stats": {"df": Counter(), "N": 0, "avgdl": 1.0},
        "emb_cache": {},
        "messages": [],
        "up_key": 0,
        "flash": [],
        "last_prompt": "",
        "inspector_hits": None,
        "inspector_query": "",
        "nav": "Dashboard",
        "nav_migrated": False,
        "mode": LEXICAL,
        "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
        "top_k": 5,
        "min_rel": 0.15,
        "chunk_size": 180,
        "chunk_overlap": 30,
        "provider": P_EXTRACTIVE,
        "temperature": 0.2,
        "max_tokens": 1024,
        "style": "Balanced",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def dense_available() -> bool:
    return bool(
        importlib.util.find_spec("sentence_transformers") and importlib.util.find_spec("numpy")
    )


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()) if w not in STOPWORDS and len(w) > 1
    ]


def read_file(name: str, data: bytes) -> str:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext in {"txt", "md", "csv", "json", "log"}:
        return data.decode("utf-8", errors="ignore")
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support requires the 'pypdf' package.") from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == "docx":
        try:
            import docx  # python-docx
        except ImportError as exc:
            raise RuntimeError("DOCX support requires the 'python-docx' package.") from exc
        document = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in document.paragraphs)
    raise RuntimeError(f"Unsupported file type: .{ext}")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph-aware chunking with word-based size and overlap."""
    overlap = min(overlap, max(0, size // 2))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para.split()) <= size:
            units.append(para)
        else:
            units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip())

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        n = len(unit.split())
        if n > size:
            if current:
                chunks.append("\n\n".join(current))
                current, current_len = [], 0
            words = unit.split()
            step = max(1, size - overlap)
            for i in range(0, len(words), step):
                chunks.append(" ".join(words[i : i + size]))
            continue
        if current_len + n > size and current:
            chunks.append("\n\n".join(current))
            carry: list[str] = []
            carried = 0
            for item in reversed(current):
                w = len(item.split())
                if carried + w > overlap:
                    break
                carry.insert(0, item)
                carried += w
            current, current_len = carry, carried
        current.append(unit)
        current_len += n
    if current:
        chunks.append("\n\n".join(current))
    return [c for c in chunks if len(c.split()) >= 3]


def rebuild_stats() -> None:
    chunks = st.session_state.chunks
    df: Counter = Counter()
    for c in chunks:
        df.update(c["tf"].keys())
    total = sum(c["len"] for c in chunks)
    st.session_state.stats = {
        "df": df,
        "N": len(chunks),
        "avgdl": (total / len(chunks)) if chunks else 1.0,
    }


def make_chunks(doc_id: str, name: str, text: str) -> list[dict]:
    size = st.session_state.get("chunk_size", 180)
    overlap = st.session_state.get("chunk_overlap", 30)
    out = []
    for i, piece in enumerate(chunk_text(text, size, overlap)):
        tokens = tokenize(piece)
        out.append(
            {
                "id": f"{doc_id}:{i}",
                "doc_id": doc_id,
                "source": name,
                "idx": i,
                "text": piece,
                "tf": Counter(tokens),
                "len": max(1, len(tokens)),
            }
        )
    return out


def add_document(name: str, text: str, file_bytes: int | None = None) -> tuple[str, str]:
    text = text.strip()
    if len(text.split()) < 5:
        return "err", f"{name}: no extractable text was found."
    doc_id = hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    if doc_id in st.session_state.docs:
        return "warn", f"{name}: identical content is already indexed."
    chunks = make_chunks(doc_id, name, text)
    if not chunks:
        return "err", f"{name}: the text was too short to index."
    st.session_state.docs[doc_id] = {
        "name": name,
        "text": text,
        "chars": len(text),
        "file_bytes": file_bytes,
        "words": len(text.split()),
        "n_chunks": len(chunks),
        "added": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    st.session_state.chunks.extend(chunks)
    return "ok", f"{name}: indexed {len(chunks)} passages."


def remove_document(doc_id: str) -> None:
    st.session_state.docs.pop(doc_id, None)
    st.session_state.chunks = [c for c in st.session_state.chunks if c["doc_id"] != doc_id]
    rebuild_stats()


def reindex_all() -> None:
    docs = dict(st.session_state.docs)
    st.session_state.chunks = []
    for doc_id, meta in docs.items():
        chunks = make_chunks(doc_id, meta["name"], meta["text"])
        meta["n_chunks"] = len(chunks)
        st.session_state.chunks.extend(chunks)
    st.session_state.emb_cache = {}
    rebuild_stats()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def bm25_scores(q_tokens: list[str], chunks: list[dict], stats: dict, k1: float = 1.5, b: float = 0.75):
    n_docs = stats["N"]
    avgdl = stats["avgdl"] or 1.0
    scores = []
    for c in chunks:
        score = 0.0
        for term in set(q_tokens):
            f = c["tf"].get(term, 0)
            if not f:
                continue
            n = stats["df"][term]
            idf = math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * c["len"] / avgdl))
        scores.append(score)
    return scores


@st.cache_resource(show_spinner=False)
def load_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def dense_scores(query: str, chunks: list[dict], model_name: str) -> list[float]:
    import numpy as np

    model = load_embedder(model_name)
    cache = st.session_state.emb_cache
    missing = [c for c in chunks if (model_name, c["id"]) not in cache]
    if missing:
        vectors = model.encode([c["text"] for c in missing], normalize_embeddings=True, show_progress_bar=False)
        for c, v in zip(missing, vectors):
            cache[(model_name, c["id"])] = v
    matrix = np.vstack([cache[(model_name, c["id"])] for c in chunks])
    q_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    return (matrix @ q_vec).tolist()


def retrieve(query: str, top_k: int, mode: str, min_rel: float, embed_model: str) -> list[dict]:
    """Return hits: {source, idx, text, score, rel, bm25, dense}."""
    if CUSTOM_RETRIEVER is not None:
        raw = CUSTOM_RETRIEVER(query, top_k) or []
        top = max((float(r.get("score", 0)) for r in raw), default=0) or 1.0
        return [
            {
                "source": r.get("source", "custom"),
                "idx": i,
                "text": r["text"],
                "score": float(r.get("score", 0)),
                "rel": max(0.0, min(1.0, float(r.get("score", 0)) / top)),
                "bm25": None,
                "dense": None,
            }
            for i, r in enumerate(raw[:top_k])
        ]

    chunks = st.session_state.chunks
    if not chunks:
        return []
    n = len(chunks)
    bm = dn = None
    if mode in (LEXICAL, HYBRID):
        bm = bm25_scores(tokenize(query), chunks, st.session_state.stats)
    if mode in (SEMANTIC, HYBRID):
        dn = dense_scores(query, chunks, embed_model)

    if mode == LEXICAL:
        final = bm
    elif mode == SEMANTIC:
        final = dn
    else:
        final = [0.0] * n
        for arr in (bm, dn):
            order = sorted(range(n), key=lambda i: -arr[i])
            for rank, i in enumerate(order):
                if arr is dn or arr[i] > 0:
                    final[i] += 1.0 / (60 + rank + 1)

    order = sorted(range(n), key=lambda i: -final[i])[:top_k]
    top = final[order[0]] if order else 0.0
    hits = []
    for i in order:
        if final[i] <= 0:
            continue
        rel = max(0.0, final[i]) if mode == SEMANTIC else (final[i] / top if top > 0 else 0.0)
        rel = min(1.0, rel)
        if rel < min_rel:
            continue
        c = chunks[i]
        hits.append(
            {
                "source": c["source"],
                "idx": c["idx"],
                "text": c["text"],
                "score": final[i],
                "rel": rel,
                "bm25": bm[i] if bm else None,
                "dense": dn[i] if dn else None,
            }
        )
    return hits


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
STYLE_INSTRUCTIONS = {
    "Concise": "Answer in a few direct sentences.",
    "Balanced": "Answer clearly with enough detail to be complete, using short paragraphs or a list when helpful.",
    "Detailed": "Give a thorough, well-structured answer, covering nuances and caveats found in the context.",
}


def build_messages(query: str, hits: list[dict], history: list[dict], style: str):
    context = "\n\n".join(f"[{i + 1}] (source: {h['source']})\n{h['text']}" for i, h in enumerate(hits))
    system = (
        "You are a precise assistant that answers strictly from the provided context passages. "
        "Cite supporting passages with bracketed numbers such as [1] or [2]. "
        "If the context does not contain the answer, say so plainly instead of guessing. "
        + STYLE_INSTRUCTIONS.get(style, "")
    )
    recent = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    user = f"Context passages:\n\n{context}\n\nQuestion: {query}"
    return system, recent + [{"role": "user", "content": user}]


def http_json(url: str, payload: dict, headers: dict, timeout: int = 120) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:400]
        raise RuntimeError(f"The provider returned HTTP {exc.code}. {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach the provider: {exc.reason}") from exc


def extractive_answer(query: str, hits: list[dict], max_sentences: int = 4) -> str:
    q_terms = set(tokenize(query))
    candidates = []
    for i, h in enumerate(hits):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", h["text"]):
            sentence = sentence.strip().lstrip("#").strip()
            if len(sentence.split()) < 5:
                continue
            overlap = len(q_terms & set(tokenize(sentence)))
            if overlap:
                candidates.append((overlap * (h["rel"] + 0.5), i, sentence))
    candidates.sort(key=lambda x: -x[0])
    picked = sorted(candidates[:max_sentences], key=lambda x: x[1])
    if not picked:
        return "The indexed documents do not contain a passage that directly addresses this question."
    body = "\n\n".join(f"{s} [{i + 1}]" for _, i, s in picked)
    return body + "\n\n*Extractive answer assembled from the most relevant sentences. Configure a model provider in the sidebar for synthesised answers.*"


def generate(query: str, hits: list[dict], history: list[dict], cfg: dict) -> str:
    provider = cfg["provider"]
    if provider == P_CUSTOM and CUSTOM_GENERATOR is not None:
        return CUSTOM_GENERATOR(query, [h["text"] for h in hits], history)
    if provider == P_EXTRACTIVE:
        return extractive_answer(query, hits)

    system, messages = build_messages(query, hits, history, cfg["style"])
    st.session_state.last_prompt = f"SYSTEM\n{system}\n\n" + "\n\n".join(
        f"{m['role'].upper()}\n{m['content']}" for m in messages
    )

    if provider == P_OPENAI:
        if not cfg["api_key"]:
            raise RuntimeError("An API key is required for the OpenAI-compatible provider.")
        base = cfg["base_url"].rstrip("/")
        data = http_json(
            f"{base}/chat/completions",
            {
                "model": cfg["model"],
                "temperature": cfg["temperature"],
                "max_tokens": cfg["max_tokens"],
                "messages": [{"role": "system", "content": system}] + messages,
            },
            {"Authorization": f"Bearer {cfg['api_key']}"},
        )
        return data["choices"][0]["message"]["content"]

    if provider == P_ANTHROPIC:
        if not cfg["api_key"]:
            raise RuntimeError("An API key is required for the Anthropic provider.")
        data = http_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": cfg["model"],
                "temperature": cfg["temperature"],
                "max_tokens": cfg["max_tokens"],
                "system": system,
                "messages": messages,
            },
            {"x-api-key": cfg["api_key"], "anthropic-version": "2023-06-01"},
        )
        return "".join(b.get("text", "") for b in data.get("content", []))

    if provider == P_OLLAMA:
        base = cfg["base_url"].rstrip("/")
        data = http_json(
            f"{base}/api/chat",
            {
                "model": cfg["model"],
                "stream": False,
                "options": {"temperature": cfg["temperature"], "num_predict": cfg["max_tokens"]},
                "messages": [{"role": "system", "content": system}] + messages,
            },
            {},
            timeout=300,
        )
        return data["message"]["content"]

    raise RuntimeError("Unknown provider.")


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def esc(text: str) -> str:
    return html.escape(str(text))


def highlight(text: str, terms: list[str]) -> str:
    safe = esc(text)
    for term in sorted(set(terms), key=len, reverse=True):
        if len(term) < 3:
            continue
        safe = re.sub(rf"(?i)\b({re.escape(term)}\w*)", r"<mark>\1</mark>", safe)
    return safe


def notice(kind: str, text: str) -> None:
    st.markdown(f'<div class="ka-notice {kind}">{esc(text)}</div>', unsafe_allow_html=True)


def stat_cards(items: list[tuple[str, str]]) -> None:
    icons = {
        "Uploaded documents": "▤",
        "Indexed chunks": "☷",
        "Retrieval method": "⚗",
        "Uploaded Documents": "▤",
        "Indexed Chunks": "☷",
        "Retrieval Method": "⚗",
        "Generation Mode": "✳",
        "Documents": "▤",
        "Passages": "◈",
        "Words indexed": "✳",
        "Avg passage length": "≋",
        "Passages returned": "◈",
        "Latency": "◷",
        "Method": "⌕",
        "Passages per query": "◈",
        "Minimum relevance": "◎",
        "Generation mode": "✦",
    }
    cells = "".join(
        f'<div class="ka-stat"><div class="ka-stat-top"><div class="ka-stat-label">{esc(label)}</div>'
        f'<span class="ka-stat-icon" aria-hidden="true">{icons.get(label, "✳")}</span></div>'
        f'<div class="ka-stat-value">{esc(value)}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="ka-stats">{cells}</div>', unsafe_allow_html=True)


def render_header(cfg: dict) -> None:
    n_docs = len(st.session_state.docs)
    n_chunks = len(st.session_state.chunks)
    index_tag = (
        f'<span class="ka-tag ok">{n_docs} documents / {n_chunks} passages</span>'
        if n_chunks
        else '<span class="ka-tag warn">Index empty</span>'
    )
    provider = "Project pipeline" if CUSTOM_GENERATOR and cfg["provider"] == P_CUSTOM else cfg["provider"].split(" (")[0]
    st.markdown(
        f"""
        <div class="ka-header">
            <div class="ka-header-brand">
                <span class="ka-header-mark" aria-hidden="true">✦</span>
                <div>
                <div class="ka-title">{esc(APP_NAME)}</div>
                <div class="ka-sub">{esc(APP_TAGLINE)}</div>
                </div>
            </div>
            <div class="ka-tags">
                {index_tag}
                <span class="ka-tag">Retrieval: {esc(cfg['mode'].split(' (')[0])}</span>
                <span class="ka-tag">Generation: {esc(provider)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(hits: list[dict], query: str) -> None:
    terms = tokenize(query)
    with st.expander(f"Sources ({len(hits)} passages)"):
        for i, h in enumerate(hits, start=1):
            pct = int(round(h["rel"] * 100))
            body = h["text"] if len(h["text"]) <= 900 else h["text"][:900].rsplit(" ", 1)[0] + " ..."
            st.markdown(
                f"""
                <div class="ka-source">
                  <div class="ka-source-head">
                    <span class="ka-badge">{i}</span>
                    <span class="ka-source-name">{esc(h['source'])}</span>
                    <span class="ka-source-pos">passage {h['idx'] + 1}</span>
                    <span class="ka-bar"><div style="width:{pct}%"></div></span>
                    <span class="ka-pct">{pct}%</span>
                  </div>
                  <div class="ka-source-body">{highlight(body, terms)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_message(message: dict) -> None:
    role = message["role"]
    with st.chat_message(role):
        label = "You" if role == "user" else "Assistant"
        st.markdown(f'<div class="ka-role ka-role-{role}">{label}</div>', unsafe_allow_html=True)
        st.markdown(message["content"])
        if role == "assistant":
            if message.get("hits"):
                render_sources(message["hits"], message.get("query", ""))
            meta = message.get("meta")
            if meta:
                st.markdown(
                    f'<div class="ka-meta"><span>Retrieval {meta["retrieval_ms"]} ms</span>'
                    f'<span>Generation {meta["generation_ms"]} ms</span>'
                    f'<span>{esc(meta["provider"])}</span>'
                    f'<span>{meta["n_hits"]} passages</span></div>',
                    unsafe_allow_html=True,
                )


def export_markdown() -> str:
    lines = [f"# {APP_NAME} - conversation export", f"Generated {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in st.session_state.messages:
        lines.append(f"## {'User' if m['role'] == 'user' else 'Assistant'}")
        lines.append(m["content"])
        if m.get("hits"):
            lines.append("\n**Sources**")
            for i, h in enumerate(m["hits"], start=1):
                lines.append(f"{i}. {h['source']} (passage {h['idx'] + 1}, relevance {int(h['rel'] * 100)}%)")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[dict, str]:
    sb = st.sidebar
    sb.markdown(
        f'<div class="ka-brand-row"><span class="ka-brand-mark" aria-hidden="true">✦</span>'
        f'<div><div class="ka-brand">{esc(APP_NAME)}</div>'
        '<div class="ka-brand-sub">Workspace controls</div></div></div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.nav_migrated:
        if st.session_state.nav in {"Assistant", "Knowledge base", "Retrieval inspector"}:
            st.session_state.nav = "Dashboard"
        st.session_state.nav_migrated = True
    sb.markdown('<div class="ka-section">Workspace</div>', unsafe_allow_html=True)
    view = sb.radio(
        "Navigation",
        ["Dashboard", "Assistant", "Knowledge base", "Retrieval inspector", "Settings"],
        format_func=lambda item: f"{NAV_ICONS[item]} {item}",
        label_visibility="collapsed",
        key="nav",
    )

    # Knowledge base
    sb.markdown('<div class="ka-section">Knowledge base</div>', unsafe_allow_html=True)
    files = sb.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md", "docx", "csv", "json"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.up_key}",
        help="PDF, DOCX, TXT, Markdown, CSV and JSON are supported.",
    )
    if sb.button("Add to knowledge base", type="primary", disabled=not files):
        results = []
        progress = sb.progress(0.0)
        for n, f in enumerate(files, start=1):
            try:
                data = f.getvalue()
                results.append(add_document(f.name, read_file(f.name, data), len(data)))
            except Exception as exc:  # noqa: BLE001
                results.append(("err", f"{f.name}: {exc}"))
            progress.progress(n / len(files))
        rebuild_stats()
        st.session_state.flash = results
        st.session_state.up_key += 1
        st.rerun()
    modes = [LEXICAL] + ([SEMANTIC, HYBRID] if dense_available() else [])
    if st.session_state.mode not in modes:
        st.session_state.mode = LEXICAL
    providers = [P_EXTRACTIVE, P_OPENAI, P_ANTHROPIC, P_OLLAMA] + ([P_CUSTOM] if CUSTOM_GENERATOR else [])
    if st.session_state.provider not in providers:
        st.session_state.provider = P_EXTRACTIVE
    provider = st.session_state.provider
    cfg = {
        "mode": st.session_state.mode,
        "embed_model": st.session_state.embed_model,
        "top_k": st.session_state.top_k,
        "min_rel": st.session_state.min_rel,
        "provider": provider,
        "model": st.session_state.get(f"model_{provider}", DEFAULT_MODELS.get(provider, "")),
        "api_key": "",
        "base_url": "",
        "temperature": st.session_state.temperature,
        "max_tokens": st.session_state.max_tokens,
        "style": st.session_state.style,
    }
    if provider == P_OPENAI:
        cfg["base_url"] = st.session_state.get("base_openai", "https://api.openai.com/v1")
        cfg["api_key"] = st.session_state.get("key_openai", os.environ.get("OPENAI_API_KEY", ""))
    elif provider == P_ANTHROPIC:
        cfg["api_key"] = st.session_state.get("key_anthropic", os.environ.get("ANTHROPIC_API_KEY", ""))
    elif provider == P_OLLAMA:
        cfg["base_url"] = st.session_state.get("base_ollama", "http://localhost:11434")

    if view == "Settings":
        if sb.button("Load sample document"):
            st.session_state.flash = [add_document(*SAMPLE_DOCUMENT)]
            rebuild_stats()
            st.rerun()

        sb.markdown('<div class="ka-section">Retrieval</div>', unsafe_allow_html=True)
        cfg["mode"] = sb.selectbox("Method", modes, key="mode")
        if not dense_available():
            sb.caption("Install sentence-transformers and numpy to enable semantic and hybrid retrieval.")
        if cfg["mode"] != LEXICAL:
            cfg["embed_model"] = sb.text_input(
                "Embedding model",
                value="sentence-transformers/all-MiniLM-L6-v2",
                key="embed_model",
            )
        cfg["top_k"] = sb.slider("Passages to retrieve", 1, 12, 5, key="top_k")
        cfg["min_rel"] = sb.slider("Minimum relevance", 0.0, 1.0, 0.15, 0.05, key="min_rel")
        c1, c2 = sb.columns(2)
        c1.number_input("Chunk size (words)", 40, 800, 180, 10, key="chunk_size")
        c2.number_input("Overlap (words)", 0, 200, 30, 5, key="chunk_overlap")
        if sb.button("Rebuild index", disabled=not st.session_state.docs):
            reindex_all()
            st.session_state.flash = [("ok", "Index rebuilt with the current chunking settings.")]
            st.rerun()

        sb.markdown('<div class="ka-section">Generation</div>', unsafe_allow_html=True)
        cfg["provider"] = sb.selectbox("Provider", providers, key="provider")
        if cfg["provider"] in DEFAULT_MODELS:
            cfg["model"] = sb.text_input(
                "Model",
                value=DEFAULT_MODELS[cfg["provider"]],
                key=f"model_{cfg['provider']}",
            )
            if cfg["provider"] == P_OPENAI:
                cfg["base_url"] = sb.text_input(
                    "Base URL",
                    value="https://api.openai.com/v1",
                    key="base_openai",
                )
                cfg["api_key"] = sb.text_input(
                    "API key",
                    type="password",
                    value=os.environ.get("OPENAI_API_KEY", ""),
                    key="key_openai",
                )
            elif cfg["provider"] == P_ANTHROPIC:
                cfg["api_key"] = sb.text_input(
                    "API key",
                    type="password",
                    value=os.environ.get("ANTHROPIC_API_KEY", ""),
                    key="key_anthropic",
                )
            else:
                cfg["base_url"] = sb.text_input(
                    "Server URL",
                    value="http://localhost:11434",
                    key="base_ollama",
                )
            cfg["temperature"] = sb.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temperature")
            cfg["max_tokens"] = sb.number_input("Max output tokens", 128, 8192, 1024, 128, key="max_tokens")
            cfg["style"] = sb.radio("Answer style", list(STYLE_INSTRUCTIONS), index=1, horizontal=True, key="style")

        if sb.button("Apply Configuration", type="primary", key="apply_config"):
            st.session_state.flash = [("ok", "Current retrieval and generation settings are active.")]
            st.rerun()

        sb.markdown('<div class="ka-section">Session</div>', unsafe_allow_html=True)
        if sb.button("Clear conversation", disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()
        sb.download_button(
            "Export conversation",
            data=export_markdown(),
            file_name=f"conversation_{datetime.now():%Y%m%d_%H%M}.md",
            mime="text/markdown",
            disabled=not st.session_state.messages,
        )

    sb.markdown(
        '<div class="ka-weather-card"><div class="ka-weather-eyebrow">Weather</div>'
        '<div class="ka-weather-main"><span class="ka-weather-temp">28°C</span>'
        '<span class="ka-weather-condition">☀ Sunny</span></div></div>',
        unsafe_allow_html=True,
    )
    return cfg, view


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def show_flash() -> None:
    flash = st.session_state.flash
    st.session_state.flash = []
    for level, text in flash:
        notice({"ok": "ok", "warn": "warn", "err": "err"}.get(level, ""), text)


def answer_question(query: str, cfg: dict) -> dict:
    history = list(st.session_state.messages)
    with st.status("Searching knowledge base", expanded=False) as status:
        t0 = time.perf_counter()
        hits = retrieve(query, cfg["top_k"], cfg["mode"], cfg["min_rel"], cfg["embed_model"])
        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        if not hits:
            status.update(label="No relevant passages found", state="complete")
            return {
                "role": "assistant",
                "content": "No passages in the knowledge base were relevant enough to answer this question. "
                "Try rephrasing, lowering the minimum relevance, or adding more documents.",
                "hits": [],
                "query": query,
                "meta": {"retrieval_ms": retrieval_ms, "generation_ms": 0, "provider": "n/a", "n_hits": 0},
            }
        status.update(label=f"Retrieved {len(hits)} passages. Generating answer", state="running")
        t1 = time.perf_counter()
        try:
            text = generate(query, hits, history, cfg)
            state, label = "complete", "Answer ready"
        except Exception as exc:  # noqa: BLE001
            text = f"The answer could not be generated. {exc}"
            state, label = "error", "Generation failed"
        generation_ms = int((time.perf_counter() - t1) * 1000)
        status.update(label=label, state=state)
    provider_name = cfg["provider"].split(" (")[0] + (f" - {cfg['model']}" if cfg["model"] else "")
    return {
        "role": "assistant",
        "content": text,
        "hits": hits,
        "query": query,
        "meta": {"retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "provider": provider_name, "n_hits": len(hits)},
    }


def format_file_size(size: int | None) -> str:
    if size is None:
        return "Size not recorded"
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def render_document_card(doc_id: str, meta: dict, allow_remove: bool = False) -> None:
    extension = meta["name"].rsplit(".", 1)[-1].upper() if "." in meta["name"] else "DOCUMENT"
    st.markdown(
        f'<div class="ka-doc-card"><div class="ka-doc-top"><div>'
        f'<div class="ka-doc-name">{esc(meta["name"])}</div>'
        f'<div class="ka-doc-type">{extension} document</div></div>'
        f'<div class="ka-doc-status">Indexed</div></div>'
        f'<div class="ka-doc-progress"><span></span></div>'
        f'<div class="ka-doc-meta">{format_file_size(meta.get("file_bytes"))} · '
        f'{meta["n_chunks"]} passages · {meta["words"]:,} words</div></div>',
        unsafe_allow_html=True,
    )
    if allow_remove and st.button("Remove document", key=f"remove_{doc_id}"):
        if st.session_state.get("kb_doc") == doc_id:
            st.session_state.pop("kb_doc", None)
        remove_document(doc_id)
        st.session_state.flash = [("ok", f"Removed {meta['name']}.")]
        st.rerun()


def navigate_to_assistant() -> None:
    st.session_state.nav = "Assistant"


def navigate_to_knowledge_base() -> None:
    st.session_state.nav = "Knowledge base"


def view_dashboard(cfg: dict) -> None:
    docs = st.session_state.docs
    chunks = st.session_state.chunks
    provider = cfg["provider"].split(" (")[0]
    st.markdown(
        f'<section class="ka-hero ka-hero-feature"><div class="ka-hero-copy">'
        f'<div class="ka-eyebrow">KNOWLEDGE WORKSPACE</div>'
        f'<h1>Explore <span class="ka-highlight">your</span> knowledge.</h1>'
        f'<p>Ask questions, discover insights, and explore your documents intelligently.</p>'
        f'</div></section>',
        unsafe_allow_html=True,
    )
    stat_cards(
        [
            ("Uploaded Documents", str(len(docs))),
            ("Indexed Chunks", f"{len(chunks):,}"),
            ("Retrieval Method", cfg["mode"].split(" (")[0]),
            ("Generation Mode", provider),
        ]
    )
    left, right = st.columns([1.45, 1])
    with left:
        heading, view_all = st.columns([1, 0.24], vertical_alignment="center")
        heading.markdown('<div class="ka-h">Recent documents</div>', unsafe_allow_html=True)
        view_all.button(
            "View all →",
            key="dashboard_view_all",
            on_click=navigate_to_knowledge_base,
        )
        if docs:
            recent = list(docs.items())[-4:][::-1]
            for doc_id, meta in recent:
                render_document_card(doc_id, meta)
        else:
            st.markdown(
                '<div class="ka-empty ka-dashboard-empty"><span class="ka-folder-icon" aria-hidden="true">'
                '<svg viewBox="0 0 24 20" width="26" height="22" fill="none" xmlns="http://www.w3.org/2000/svg">'
                '<path d="M2 4.5a2 2 0 0 1 2-2h5l2 2h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-11Z" '
                'stroke="#FF171F" stroke-width="1.7" stroke-linejoin="round"/></svg>'
                '</span>'
                '<h3>Your workspace is ready</h3>'
                '<p>Add a document from the sidebar to create a searchable knowledge base. '
                'PDFs, DOCX, Markdown and more are supported.</p></div>',
                unsafe_allow_html=True,
            )
    with right:
        st.markdown('<div class="ka-h">Continue working</div>', unsafe_allow_html=True)
        with st.container(key="dashboard_action"):
            st.markdown(
                '<div class="ka-action-card"><div class="ka-action-copy">'
                '<span class="ka-chat-icon" aria-hidden="true">'
                '<svg viewBox="0 0 28 28" width="27" height="27" fill="none" xmlns="http://www.w3.org/2000/svg">'
                '<path d="M5 5.5h18v13H13l-6 4v-4H5v-13Z" stroke="#17645F" stroke-width="1.8" '
                'stroke-linejoin="round"/><path d="M9 10h10M9 14h7" stroke="#FF6845" stroke-width="1.5" '
                'stroke-linecap="round"/></svg></span>'
                '<h3>Ask your first question.</h3>'
                '<p>Get answers from your documents using the power of AI.</p></div></div>',
                unsafe_allow_html=True,
            )
            st.button(
                "→",
                type="primary",
                key="dashboard_assistant",
                help="Open the assistant",
                on_click=navigate_to_assistant,
            )
def view_assistant(cfg: dict) -> None:
    ready = bool(st.session_state.chunks) or CUSTOM_RETRIEVER is not None
    pending = None

    if not st.session_state.messages:
        if ready:
            st.markdown(
                '<div class="ka-chat-welcome"><div class="ka-eyebrow">Knowledge Assistant</div>'
                '<h1>What would you like to understand?</h1>'
                '<p>Ask a question across your documents. Answers include verifiable sources.</p></div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(len(SUGGESTED_PROMPTS))
            for col, prompt in zip(cols, SUGGESTED_PROMPTS):
                if col.button(prompt, key=f"sugg_{prompt}"):
                    pending = prompt
        else:
            st.markdown(
                '<div class="ka-empty"><h3>Your knowledge base is empty</h3>'
                '<p>Upload documents from the sidebar, then add them to your knowledge base to begin asking questions.</p></div>',
                unsafe_allow_html=True,
            )

    for message in st.session_state.messages:
        render_message(message)

    query = st.chat_input("Ask a question about your documents", disabled=not ready) or pending
    if query:
        user_message = {"role": "user", "content": query}
        render_message(user_message)
        with st.chat_message("assistant"):
            st.markdown('<div class="ka-role ka-role-assistant">Assistant</div>', unsafe_allow_html=True)
            reply = answer_question(query, cfg)
            st.markdown(reply["content"])
            if reply["hits"]:
                render_sources(reply["hits"], query)
            m = reply["meta"]
            st.markdown(
                f'<div class="ka-meta"><span>Retrieval {m["retrieval_ms"]} ms</span>'
                f'<span>Generation {m["generation_ms"]} ms</span><span>{esc(m["provider"])}</span>'
                f'<span>{m["n_hits"]} passages</span></div>',
                unsafe_allow_html=True,
            )
        st.session_state.messages.extend([user_message, reply])


def view_knowledge_base() -> None:
    docs = st.session_state.docs
    chunks = st.session_state.chunks
    words = sum(d["words"] for d in docs.values())
    stat_cards(
        [
            ("Documents", str(len(docs))),
            ("Passages", str(len(chunks))),
            ("Words indexed", f"{words:,}"),
            ("Avg passage length", f"{(sum(c['len'] for c in chunks) // len(chunks)) if chunks else 0} terms"),
        ]
    )
    if not docs:
        notice("", "No documents have been indexed. Use the sidebar to upload files or load the sample document.")
        return

    st.markdown('<div class="ka-h">Indexed documents</div>', unsafe_allow_html=True)
    doc_items = list(docs.items())
    for offset in range(0, len(doc_items), 2):
        columns = st.columns(2)
        for column, (doc_id, meta) in zip(columns, doc_items[offset : offset + 2]):
            with column:
                render_document_card(doc_id, meta, allow_remove=True)

    names = {doc_id: d["name"] for doc_id, d in docs.items()}
    selected = st.selectbox("Document", list(names), format_func=lambda k: names[k], key="kb_doc")

    doc_chunks = [c for c in chunks if c["doc_id"] == selected]
    if doc_chunks:
        st.markdown('<div class="ka-h">Passage browser</div>', unsafe_allow_html=True)
        pos = (
            st.slider("Passage", 1, len(doc_chunks), 1, key=f"kb_pos_{selected}")
            if len(doc_chunks) > 1
            else 1
        )
        c = doc_chunks[pos - 1]
        st.markdown(
            f'<div class="ka-source"><div class="ka-source-head"><span class="ka-badge">{pos}</span>'
            f'<span class="ka-source-name">{esc(c["source"])}</span>'
            f'<span class="ka-source-pos">{len(c["text"].split())} words</span></div>'
            f'<div class="ka-source-body">{esc(c["text"])}</div></div>',
            unsafe_allow_html=True,
        )


def view_inspector(cfg: dict) -> None:
    st.markdown('<div class="ka-h">Retrieval inspector</div>', unsafe_allow_html=True)
    st.caption("Run a query against the index without generating an answer. Use this to diagnose retrieval quality.")
    query = st.text_input("Query", value=st.session_state.inspector_query, key="inspector_input")
    if st.button("Run retrieval", type="primary", disabled=not query):
        st.session_state.inspector_query = query
        try:
            t0 = time.perf_counter()
            st.session_state.inspector_hits = (
                retrieve(query, cfg["top_k"], cfg["mode"], 0.0, cfg["embed_model"]),
                int((time.perf_counter() - t0) * 1000),
            )
        except Exception as exc:  # noqa: BLE001
            st.session_state.inspector_hits = None
            notice("err", f"Retrieval failed: {exc}")

    result = st.session_state.inspector_hits
    if result:
        hits, ms = result
        if not hits:
            notice("warn", "No passages matched this query.")
        else:
            stat_cards([("Passages returned", str(len(hits))), ("Latency", f"{ms} ms"), ("Method", cfg["mode"].split(" (")[0])])
            rows = []
            for i, hit in enumerate(hits, start=1):
                bm25 = "—" if hit["bm25"] is None else f"{hit['bm25']:.3f}"
                cosine = "—" if hit["dense"] is None else f"{hit['dense']:.3f}"
                rows.append(
                    f"<tr><td>{i}</td><td>{esc(hit['source'])}</td><td>{hit['idx'] + 1}</td>"
                    f"<td>{hit['rel']:.3f}</td><td>{hit['score']:.4f}</td>"
                    f"<td>{bm25}</td><td>{cosine}</td></tr>"
                )
            st.markdown(
                '<div class="ka-inspector-table-wrap"><table class="ka-inspector-table" '
                'aria-label="Retrieval results"><thead><tr><th>Rank</th><th>Document</th>'
                '<th>Passage</th><th>Relevance</th><th>Fused / primary score</th><th>BM25</th>'
                f'<th>Cosine</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
                unsafe_allow_html=True,
            )
            render_sources(hits, st.session_state.inspector_query)

    if st.session_state.last_prompt:
        with st.expander("Last prompt sent to the model"):
            st.code(st.session_state.last_prompt, language="text")


def view_settings(cfg: dict) -> None:
    st.markdown(
        '<div class="ka-hero"><div class="ka-eyebrow">Workspace preferences</div>'
        '<h1>Settings</h1><p>Adjust retrieval and generation controls in the sidebar. '
        'The current configuration is shown below.</p></div>',
        unsafe_allow_html=True,
    )
    provider = cfg["provider"].split(" (")[0]
    stat_cards(
        [
            ("Retrieval method", cfg["mode"].split(" (")[0]),
            ("Passages per query", str(cfg["top_k"])),
            ("Minimum relevance", f"{cfg['min_rel']:.0%}"),
            ("Generation mode", provider),
        ]
    )
    st.markdown('<div class="ka-h">Index configuration</div>', unsafe_allow_html=True)
    st.caption(
        f"Chunks contain {st.session_state.get('chunk_size', 180)} words with "
        f"{st.session_state.get('chunk_overlap', 30)} words of overlap. "
        "Use Rebuild index in the sidebar to apply changed chunk settings to existing documents."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    cfg, view = render_sidebar()
    render_header(cfg)
    show_flash()
    if view == "Dashboard":
        view_dashboard(cfg)
    elif view == "Assistant":
        view_assistant(cfg)
    elif view == "Knowledge base":
        view_knowledge_base()
    elif view == "Retrieval inspector":
        view_inspector(cfg)
    else:
        view_settings(cfg)


main()
