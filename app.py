import base64
import io
import json
import urllib.error
import urllib.request
import streamlit as st
from google import genai
from google.genai import errors, types
from groq import Groq
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

st.set_page_config(page_title="SJT Dual-Model Chat", layout="centered")

# 15,000 ms (15s) per-model timeout so stalled requests fail over quickly
gemini_client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=15000),
)
groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"])
openrouter_key = st.secrets.get("OPENROUTER_API_KEY", "")

# Ordered by speed & separate serving pools (all free-tier multimodal on Gemini API)
GEMINI_MODELS = [
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.1-flash-lite", None),
    ("gemini-3.6-flash", "minimal"),
    ("gemini-3.8-flash", "low"),
    ("gemma-4-26b-a4b-it", None),
]
OPENROUTER_VISION_MODEL = "nvidia/nemotron-3.5-super-vl:free"
GROQ_MODEL = "openai/gpt-oss-120b"


def call_openrouter(prompt, jpeg_bytes=None):
    if jpeg_bytes:
        b64 = base64.b64encode(jpeg_bytes).decode("utf-8")
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
    else:
        content = prompt

    payload = json.dumps(
        {
            "model": OPENROUTER_VISION_MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1024,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://streamlit.app",
            "X-Title": "SJT Debate Assistant",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:180]
        raise RuntimeError(f"HTTP {e.code}: {body}") from e

    text = (data.get("choices") or [{}])[0].get("message", {}).get("content")
    if not text:
        raise RuntimeError("OpenRouter returned empty content")
    return text


def call_step1(prompt, jpeg_bytes=None, status=None):
    contents = (
        [types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"), prompt]
        if jpeg_bytes
        else prompt
    )
    failures = []

    for model_name, level in GEMINI_MODELS:
        if status:
            status.update(label=f"Step 1/2: Trying {model_name}...", state="running")
        cfg = (
            types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=level)
            )
            if level
            else None
        )
        try:
            resp = gemini_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=cfg,
            )
            text = resp.text
            if not text:
                reason = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
                if not reason and resp.candidates:
                    reason = resp.candidates[0].finish_reason
                raise RuntimeError(f"empty response (reason: {reason})")
            return text, model_name
        except Exception as e:
            code = getattr(e, "code", None)
            if isinstance(e, errors.ClientError) and code in (401, 403):
                raise RuntimeError(f"Gemini auth error ({code}) on {model_name}: {e}") from e
            msg = getattr(e, "message", str(e))
            failures.append(f"{model_name}: {type(e).__name__} ({code}) {str(msg)[:160]}")

    if openrouter_key:
        if status:
            status.update(label="Google busy — trying OpenRouter fallback...", state="running")
        try:
            return call_openrouter(prompt, jpeg_bytes), OPENROUTER_VISION_MODEL
        except Exception as e:
            failures.append(f"{OPENROUTER_VISION_MODEL}: {type(e).__name__}: {str(e)[:160]}")

    raise RuntimeError("All Step 1 models failed:\n- " + "\n- ".join(failures))


def stream_groq(prompt):
    stream = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="low",
        max_tokens=2048,
        temperature=0.3,
        stream=True,
        extra_body={"include_reasoning": False},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def compress_image(file_obj, max_side=1280):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(file_obj.getvalue()))).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return img, buf.getvalue()


def get_history():
    return "\n".join(
        f"{m['role'].upper()}: {m['content'][:500]}"
        for m in st.session_state.messages[-6:]
    ) or "None yet."


st.title("SJT Debate Assistant")

if "firm_context" not in st.session_state:
    st.session_state.firm_context = (
        "General Investment Banking / Finance internship. "
        "Key competencies: integrity, commercial awareness, ownership, teamwork, risk management."
    )
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Assessment Context")
    st.session_state.firm_context = st.text_area(
        "Firm name, role & core values:",
        value=st.session_state.firm_context,
        height=150,
    )
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

uploaded_file = st.file_uploader(
    "Upload photo from gallery",
    type="image",
    accept_multiple_files=False,
)
camera_file = st.camera_input("Or snap directly (stays in browser)", resolution="1080p")
active_file = camera_file or uploaded_file

analyze_clicked = False
if active_file is not None:
    st.caption(f"Loaded: {active_file.name} ({active_file.size / 1024:.0f} KB, {active_file.type})")
    analyze_clicked = st.button("Analyze Photo & Debate")

text_input = st.chat_input("Or paste/type a question or follow-up...")

if analyze_clicked:
    try:
        display_img, jpeg_bytes = compress_image(active_file)
    except Exception as e:
        st.error(f"Could not read image: {type(e).__name__}: {e}")
        st.stop()

    st.image(display_img, caption="Uploaded Question", use_container_width=True)
    past_context = get_history()

    with st.status("Step 1/2: Reading image & Model A answering...", expanded=False) as status:
        gemini_prompt = (
            f"Firm/Role Context: {st.session_state.firm_context}\n"
            f"Recent Q&As:\n{past_context}\n\n"
            "1. Transcribe the exact question and options briefly.\n"
            "2. Give your independent ranking (Most to Least Effective if SJT) or concise best answer in under 80 words.\n"
            "Format:\nQ: ...\nMODEL A: ..."
        )
        try:
            step1_res, model_used = call_step1(gemini_prompt, jpeg_bytes, status)
        except Exception as e:
            status.update(label="Step 1 failed", state="error", expanded=True)
            st.error(str(e))
            st.stop()
        status.update(label=f"Step 2/2: {GROQ_MODEL} critiquing {model_used}...", state="running")

    groq_prompt = (
        f"Firm/Role Context: {st.session_state.firm_context}\n"
        f"Recent Q&As:\n{past_context}\n\n"
        f"Question & Model A's take:\n{step1_res}\n\n"
        "Independently evaluate the question against the firm's values, critique Model A "
        "(risk vs. hierarchy vs. commercial speed), and output concisely:\n"
        "1. **Key Debate Point** (1-2 sentences on where you agree/disagree with Model A)\n"
        "2. **Final Best Answer** (clear, decisive ranking or response)"
    )
    try:
        with st.chat_message("assistant"):
            final_verdict = st.write_stream(stream_groq(groq_prompt)) or ""
            st.caption(f"Models used: {model_used} → {GROQ_MODEL}")
    except Exception as e:
        status.update(label="Step 2 failed", state="error", expanded=True)
        st.error(f"Groq error ({type(e).__name__}): {e}")
        st.stop()

    status.update(label="Done", state="complete")
    q_summary = step1_res.split("MODEL A:")[0].strip() if "MODEL A:" in step1_res else "[Image Question]"
    st.session_state.messages.append({"role": "user", "content": q_summary})
    st.session_state.messages.append({"role": "assistant", "content": final_verdict})

elif text_input:
    past_context = get_history()
    st.session_state.messages.append({"role": "user", "content": text_input})
    with st.chat_message("user"):
        st.markdown(text_input)

    with st.status("Step 1/2: Model A answering...", expanded=False) as status:
        prompt_a = (
            f"Context: {st.session_state.firm_context}\nHistory:\n{past_context}\n"
            f"Question: {text_input}\nGive your independent answer/ranking concisely (under 80 words)."
        )
        try:
            step1_init, model_used = call_step1(prompt_a, None, status)
        except Exception as e:
            status.update(label="Step 1 failed", state="error", expanded=True)
            st.error(str(e))
            st.stop()
        status.update(label=f"Step 2/2: {GROQ_MODEL} critiquing {model_used}...", state="running")

    groq_prompt = (
        f"Context: {st.session_state.firm_context}\nHistory:\n{past_context}\n"
        f"Question: {text_input}\nModel A said:\n{step1_init}\n\n"
        "Critique Model A briefly against the firm's values and output concisely:\n"
        "1. **Key Debate Point** (1-2 sentences)\n"
        "2. **Final Best Answer**"
    )
    try:
        with st.chat_message("assistant"):
            final_verdict = st.write_stream(stream_groq(groq_prompt)) or ""
            st.caption(f"Models used: {model_used} → {GROQ_MODEL}")
    except Exception as e:
        status.update(label="Step 2 failed", state="error", expanded=True)
        st.error(f"Groq error ({type(e).__name__}): {e}")
        st.stop()

    status.update(label="Done", state="complete")
    st.session_state.messages.append({"role": "assistant", "content": final_verdict})
