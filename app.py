import os
import re
from typing import Dict, List

from bs4 import BeautifulSoup
from groq import Groq
from pypdf import PdfReader
import requests
import streamlit as st
import streamlit.components.v1 as components

DEFAULT_MODEL_ID = "openai/gpt-oss-120b"
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
MAX_CONTEXT_CHARS = 16_000


def clean_key(raw_key: object) -> str:
    """Normalize API key string by stripping whitespace and wrapping quotes."""
    if not raw_key:
        return ""
    val = str(raw_key).strip()
    if len(val) >= 2 and (
        (val.startswith('"') and val.endswith('"'))
        or (val.startswith("'") and val.endswith("'"))
    ):
        val = val[1:-1].strip()
    return val


def get_api_key() -> str:
    """Resolve GROQ_API_KEY from Streamlit secrets, environment, or session state."""
    try:
        secret_key = clean_key(st.secrets.get("GROQ_API_KEY", ""))
        if secret_key:
            return secret_key
    except Exception:
        pass

    env_key = clean_key(os.getenv("GROQ_API_KEY", ""))
    if env_key:
        return env_key

    return clean_key(st.session_state.get("groq_api_key_input", ""))


def get_groq_client(api_key: str) -> Groq:
    """Create a Groq client with the resolved API key."""
    return Groq(api_key=clean_key(api_key))


def extract_pdf_text(uploaded_file) -> str:
    """Extract text from an uploaded PDF file object."""
    reader = PdfReader(uploaded_file)
    pages_text: List[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append(f"[Page {idx}]\n{txt}")
    return "\n\n".join(pages_text).strip()


def extract_url_text(url: str) -> str:
    """Fetch and extract readable text from a web URL."""
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(clean_url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    lines = [
        line.strip()
        for line in soup.get_text(separator="\n").splitlines()
        if line.strip()
    ]
    return "\n".join(lines).strip()


def build_sources_context(
    sources: List[Dict], max_chars: int = MAX_CONTEXT_CHARS
) -> str:
    """Combine active sources into a labeled context block within character limits."""
    active_sources = [
        s for s in sources if s.get("enabled", True) and s.get("content")
    ]
    if not active_sources:
        return ""

    per_source_budget = max(1_500, max_chars // len(active_sources))
    blocks: List[str] = []

    for i, src in enumerate(active_sources, start=1):
        content = src["content"]
        if len(content) > per_source_budget:
            content = content[:per_source_budget] + "\n...[Truncated to stay within TPM limits]..."
        blocks.append(
            f"=== SOURCE {i}: {src['title']} (Type: {src['type']}) ===\n{content}"
        )

    combined = "\n\n".join(blocks)
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n...[Context capped]..."
    return combined


def run_groq(
    api_key: str,
    model_id: str,
    prompt: str,
    system_instruction: str = "",
    temperature: float = 0.3,
    max_tokens: int = 1500,
) -> str:
    """Send a chat completion request to Groq and return response text."""
    normalized_key = clean_key(api_key)
    if not normalized_key:
        raise ValueError("Groq API key is empty after trimming whitespace.")

    chosen_model = (model_id or DEFAULT_MODEL_ID).strip()
    client = get_groq_client(normalized_key)

    messages: List[Dict[str, str]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    completion = client.chat.completions.create(
        model=chosen_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = completion.choices[0].message.content if completion.choices else ""
    return (content or "").strip()


def clean_mermaid_code(raw_text: str) -> str:
    """Extract and sanitize Mermaid mindmap code from model output."""
    text = raw_text.strip()
    fenced = re.search(
        r"```(?:mermaid)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    if fenced:
        text = fenced.group(1).strip()

    if not text.lower().startswith("mindmap"):
        text = "mindmap\n  root((Notebook Topic))\n" + "\n".join(
            f"    {re.sub(r'[^\\w\\s\\-:,./]', '', line.strip('-*# ')).strip()}"
            for line in text.splitlines()
            if line.strip()
        )
    return text


def render_mermaid(mermaid_code: str, height: int = 520) -> None:
    """Render a Mermaid diagram in Streamlit using HTML/JS."""
    escaped_code = (
        mermaid_code.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
      <style>
        body {{
          margin: 0;
          padding: 12px;
          background: #ffffff;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        .mermaid {{
          display: flex;
          justify-content: center;
        }}
      </style>
    </head>
    <body>
      <div class="mermaid">
{escaped_code}
      </div>
      <script>
        mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=True)


def init_session_state() -> None:
    """Initialize all Streamlit session_state keys once."""
    defaults = {
        "sources": [],
        "messages": [],
        "summary_output": "",
        "mindmap_output": "",
        "study_notes_output": "",
        "quiz_output": "",
        "groq_api_key_input": "",
        "key_verified": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def on_api_key_change() -> None:
    """Reset verification badge when the user edits the API key input."""
    st.session_state.key_verified = False


def main() -> None:
    st.set_page_config(
        page_title="NotebookLM Studio — Groq",
        page_icon="📚",
        layout="wide",
    )
    init_session_state()

    st.title("📚 NotebookLM Studio")
    st.caption(
        "Grounded research, summarization, mind mapping, and study tools powered by **Groq**."
    )

    # Sidebar: Groq API Key, Model & Sources Manager
    with st.sidebar:
        st.header("🔑 Groq API Key")
        st.text_input(
            "Enter Groq API Key",
            type="password",
            key="groq_api_key_input",
            on_change=on_api_key_change,
            help="Paste your gsk_... key from console.groq.com and press Enter, or set GROQ_API_KEY in secrets/env.",
        )

        selected_preset = st.selectbox("Groq Model", GROQ_MODELS, index=0)
        custom_model = st.text_input(
            "Custom model override (optional)",
            placeholder="Leave blank to use selected model",
        )
        active_model = custom_model.strip() or selected_preset

        api_key = get_api_key()
        if api_key:
            st.success("Groq API key detected")
            if st.button("Test Groq Connection", use_container_width=True):
                with st.spinner("Testing Groq API key..."):
                    try:
                        ping = run_groq(
                            api_key=api_key,
                            model_id=active_model,
                            prompt="Reply with OK only.",
                            temperature=0.0,
                            max_tokens=20,
                        )
                        st.session_state.key_verified = bool(ping)
                        st.success(f"Connected ({active_model})! Response: {ping}")
                    except Exception as exc:
                        st.session_state.key_verified = False
                        st.error(f"Groq connection failed: {exc}")
        else:
            st.info("No Groq API key found yet. Paste one above and press Enter.")

        st.divider()
        st.header("📥 Add Sources")

        source_tab = st.radio(
            "Source type",
            ["PDF Files", "Web Link (URL)", "Pasted Text"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if source_tab == "PDF Files":
            uploaded_pdfs = st.file_uploader(
                "Upload one or more PDFs",
                type=["pdf"],
                accept_multiple_files=True,
            )
            if st.button(
                "Add PDFs", use_container_width=True, disabled=not uploaded_pdfs
            ):
                added = 0
                for pdf_file in uploaded_pdfs:
                    try:
                        text = extract_pdf_text(pdf_file)
                        if not text:
                            st.warning(
                                f"No extractable text found in '{pdf_file.name}'."
                            )
                            continue
                        st.session_state.sources.append(
                            {
                                "title": pdf_file.name,
                                "type": "PDF",
                                "content": text,
                                "enabled": True,
                            }
                        )
                        added += 1
                    except Exception as exc:
                        st.error(f"Failed to read '{pdf_file.name}': {exc}")
                if added:
                    st.success(f"Added {added} PDF source(s).")
                    st.rerun()

        elif source_tab == "Web Link (URL)":
            url_input = st.text_input(
                "Paste article or webpage URL",
                placeholder="https://example.com/article",
            )
            url_title = st.text_input(
                "Optional custom label", placeholder="Article Notes"
            )
            if st.button(
                "Fetch & Add Link",
                use_container_width=True,
                disabled=not url_input.strip(),
            ):
                with st.spinner("Fetching webpage content..."):
                    try:
                        text = extract_url_text(url_input)
                        if not text:
                            st.warning("Page returned no readable text.")
                        else:
                            label = url_title.strip() or url_input.strip()
                            st.session_state.sources.append(
                                {
                                    "title": label,
                                    "type": "URL",
                                    "content": text,
                                    "enabled": True,
                                }
                            )
                            st.success("Added web source.")
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Could not fetch URL: {exc}")

        else:
            note_title = st.text_input("Note title", placeholder="Lecture Notes")
            note_text = st.text_area("Paste text or notes", height=140)
            if st.button(
                "Add Text Source",
                use_container_width=True,
                disabled=not note_text.strip(),
            ):
                st.session_state.sources.append(
                    {
                        "title": note_title.strip()
                        or f"Text Note #{len(st.session_state.sources) + 1}",
                        "type": "Text",
                        "content": note_text.strip(),
                        "enabled": True,
                    }
                )
                st.success("Added text source.")
                st.rerun()

        st.divider()
        st.subheader(f"🗂️ Active Sources ({len(st.session_state.sources)})")

        if not st.session_state.sources:
            st.info("No sources added yet. Add a PDF, URL, or note above.")
        else:
            for idx, src in enumerate(st.session_state.sources):
                col_chk, col_del = st.columns([5, 1])
                with col_chk:
                    enabled = st.checkbox(
                        f"**{src['title']}** ({src['type']}, {len(src['content']):,} chars)",
                        value=src.get("enabled", True),
                        key=f"src_enabled_{idx}",
                    )
                    st.session_state.sources[idx]["enabled"] = enabled
                with col_del:
                    if st.button("🗑️", key=f"src_del_{idx}", help="Remove source"):
                        st.session_state.sources.pop(idx)
                        st.rerun()

            if st.button("Clear All Sources", use_container_width=True):
                st.session_state.sources = []
                st.rerun()

    context_text = build_sources_context(st.session_state.sources)

    if not api_key:
        st.warning(
            "Please provide a **Groq API Key** in the sidebar or via `GROQ_API_KEY` to generate responses."
        )

    # Main Workspace Tabs
    tab_chat, tab_summary, tab_mindmap, tab_studio = st.tabs(
        [
            "💬 Grounded Chat",
            "📝 Summarization",
            "🧠 Mind Map",
            "🎓 Study & Quiz Studio",
        ]
    )

    # 1. Grounded Chat
    with tab_chat:
        st.subheader("Ask Questions Grounded in Your Sources")

        if not context_text:
            st.info(
                "Add and enable at least one source in the sidebar to ground answers in your material."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_question = st.chat_input(
            "Ask anything about your uploaded PDFs, links, or notes..."
        )
        if user_question:
            current_key = get_api_key()
            if not current_key:
                st.error(
                    "Please provide a Groq API Key in the sidebar or via GROQ_API_KEY."
                )
            elif not context_text:
                st.error("Please add at least one active source first.")
            else:
                st.session_state.messages.append(
                    {"role": "user", "content": user_question}
                )
                with st.chat_message("user"):
                    st.markdown(user_question)

                chat_history_str = "\n".join(
                    f"{m['role'].upper()}: {m['content']}"
                    for m in st.session_state.messages[-6:]
                )
                prompt = (
                    f"SOURCES:\n{context_text}\n\n"
                    f"RECENT CONVERSATION:\n{chat_history_str}\n\n"
                    f"USER QUESTION:\n{user_question}\n\n"
                    "INSTRUCTIONS:\n"
                    "Answer strictly using the provided sources. Cite which source number/title "
                    "supports each point. If the sources do not contain the answer, say clearly "
                    "that the information is not in the provided sources."
                )

                with st.chat_message("assistant"):
                    with st.spinner(f"Thinking with {active_model}..."):
                        try:
                            answer = run_groq(
                                api_key=current_key,
                                model_id=active_model,
                                prompt=prompt,
                                system_instruction="You are a precise research assistant grounded in user-provided sources.",
                                temperature=0.2,
                                max_tokens=1500,
                            )
                            st.markdown(answer)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": answer}
                            )
                        except Exception as exc:
                            st.error(f"Error generating response: {exc}")

        if st.session_state.messages:
            if st.button("Clear Chat History"):
                st.session_state.messages = []
                st.rerun()

    # 2. Summarization
    with tab_summary:
        st.subheader("Source Summarization")
        summary_style = st.selectbox(
            "Summary format",
            [
                "Executive Overview & Key Takeaways",
                "Structured Section-by-Section Brief",
                "Bullet-Point Study Digest & Definitions",
            ],
        )

        if st.button(
            "Generate Summary",
            type="primary",
            disabled=not (api_key and context_text),
        ):
            prompt = (
                f"SOURCES:\n{context_text}\n\n"
                f"Create a clear, well-organized '{summary_style}' based strictly on the sources above. "
                "Include source references where helpful and highlight core concepts without inventing facts."
            )
            with st.spinner("Generating summary..."):
                try:
                    st.session_state.summary_output = run_groq(
                        api_key=api_key,
                        model_id=active_model,
                        prompt=prompt,
                        system_instruction="You synthesize source documents clearly and accurately.",
                        temperature=0.25,
                        max_tokens=1600,
                    )
                except Exception as exc:
                    st.error(f"Failed to generate summary: {exc}")

        if st.session_state.summary_output:
            st.markdown(st.session_state.summary_output)
            st.download_button(
                "Download Summary (.md)",
                data=st.session_state.summary_output,
                file_name="notebook_summary.md",
                mime="text/markdown",
            )

    # 3. Mind Map
    with tab_mindmap:
        st.subheader("Concept Mind Map")
        st.write("Generate a hierarchical mind map from your active sources.")

        if st.button(
            "Generate Mind Map",
            type="primary",
            disabled=not (api_key and context_text),
        ):
            prompt = (
                f"SOURCES:\n{context_text}\n\n"
                "Create a clean Mermaid mindmap diagram representing the central topic, major branches, "
                "and sub-concepts from the sources.\n"
                "Rules:\n"
                "- Start directly with `mindmap`\n"
                "- Use 2-space indentation per level\n"
                "- Keep node labels concise (2-6 words each) and avoid quotes or special characters like parentheses/colons inside labels\n"
                "- Output ONLY the Mermaid mindmap code."
            )
            with st.spinner("Building mind map..."):
                try:
                    raw_map = run_groq(
                        api_key=api_key,
                        model_id=active_model,
                        prompt=prompt,
                        system_instruction="You output valid Mermaid mindmap syntax only.",
                        temperature=0.2,
                        max_tokens=1200,
                    )
                    st.session_state.mindmap_output = clean_mermaid_code(raw_map)
                except Exception as exc:
                    st.error(f"Failed to generate mind map: {exc}")

        if st.session_state.mindmap_output:
            render_mermaid(st.session_state.mindmap_output, height=540)
            with st.expander("View / Copy Mermaid Source"):
                st.code(st.session_state.mindmap_output, language="mermaid")

    # 4. Study & Quiz Studio
    with tab_studio:
        st.subheader("Study Guide & Practice Quiz")
        col_a, col_b = st.columns(2)

        with col_a:
            if st.button(
                "Create Study Guide & Glossary",
                use_container_width=True,
                disabled=not (api_key and context_text),
            ):
                prompt = (
                    f"SOURCES:\n{context_text}\n\n"
                    "Build a comprehensive Study Guide from these sources containing:\n"
                    "1. Core Concepts & Key Terms (with clear definitions)\n"
                    "2. Important Relationships / Processes\n"
                    "3. Quick Revision Checklist"
                )
                with st.spinner("Creating study guide..."):
                    try:
                        st.session_state.study_notes_output = run_groq(
                            api_key=api_key,
                            model_id=active_model,
                            prompt=prompt,
                            temperature=0.3,
                            max_tokens=1800,
                        )
                    except Exception as exc:
                        st.error(f"Error creating study guide: {exc}")

        with col_b:
            num_questions = st.slider(
                "Quiz questions", min_value=3, max_value=10, value=5
            )
            if st.button(
                "Generate Practice Quiz",
                use_container_width=True,
                disabled=not (api_key and context_text),
            ):
                prompt = (
                    f"SOURCES:\n{context_text}\n\n"
                    f"Create {num_questions} multiple-choice practice questions based strictly on the sources. "
                    "Provide options A-D for each question, followed by a separate 'Answer Key & Explanations' section at the end."
                )
                with st.spinner("Generating quiz..."):
                    try:
                        st.session_state.quiz_output = run_groq(
                            api_key=api_key,
                            model_id=active_model,
                            prompt=prompt,
                            temperature=0.3,
                            max_tokens=1800,
                        )
                    except Exception as exc:
                        st.error(f"Error generating quiz: {exc}")

        if st.session_state.study_notes_output:
            st.markdown("### 📖 Study Guide")
            st.markdown(st.session_state.study_notes_output)

        if st.session_state.quiz_output:
            st.markdown("### ✍️ Practice Quiz")
            st.markdown(st.session_state.quiz_output)


if __name__ == "__main__":
    main()
