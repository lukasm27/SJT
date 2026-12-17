import io
import streamlit as st
from google import genai
from google.genai import errors, types
from groq import Groq
from PIL import Image, ImageOps

st.set_page_config(page_title="SJT Dual-Model Chat", layout="centered")

# Initialize clients (15s timeout on Gemini so slow spikes fail over immediately)
gemini_client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=15000),
)
groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# Flash-Lite defaults to minimal thinking (fastest).
# 3.8-Flash does not support "minimal", so fallback uses "low".
GEMINI_MODELS = [
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.8-flash", "low"),
]
GROQ_MODEL = "openai/gpt-oss-120b"


def call_gemini(contents):
    last_err = None
    for model_name, level in GEMINI_MODELS:
        cfg = (
            types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=level)
            )
            if level
            else None
        )
        try:
            return gemini_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=cfg,
            ).text
        except Exception as e:
            if isinstance(e, errors.ClientError) and getattr(e, "code", None) != 429:
                raise
            last_err = e
    raise last_err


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


def compress_image(uploaded_file, max_side=1280):
    img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return img, types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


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
    "Snap or upload a photo of the question",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=False,
)
text_input = st.chat_input("Or paste/type a question or follow-up...")


def get_history():
    # Keep last 3 Q&As compact so Groq stays well under its TPM cap
    return "\n".join(
        f"{m['role'].upper()}: {m['content'][:500]}"
        for m in st.session_state.messages[-6:]
    ) or "None yet."


if uploaded_file is not None:
    if st.button("Analyze Photo & Debate"):
        display_img, img_part = compress_image(uploaded_file)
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
            gemini_res = call_gemini([img_part, gemini_prompt])
            status.update(label="Step 2/2: Model B critiquing & synthesizing...", state="running")

        groq_prompt = (
            f"Firm/Role Context: {st.session_state.firm_context}\n"
            f"Recent Q&As:\n{past_context}\n\n"
            f"Question & Model A's take:\n{gemini_res}\n\n"
            "Independently evaluate the question against the firm's values, critique Model A "
            "(risk vs. hierarchy vs. commercial speed), and output concisely:\n"
            "1. **Key Debate Point** (1-2 sentences on where you agree/disagree with Model A)\n"
            "2. **Final Best Answer** (clear, decisive ranking or response)"
        )
        with st.chat_message("assistant"):
            final_verdict = st.write_stream(stream_groq(groq_prompt)) or ""

        status.update(label="Done", state="complete")
        # Save the short transcription/Model A summary so future questions remember the actual scenario
        q_summary = gemini_res.split("MODEL A:")[0].strip() if "MODEL A:" in gemini_res else "[Image Question]"
        st.session_state.messages.append({"role": "user", "content": q_summary})
        st.session_state.messages.append({"role": "assistant", "content": final_verdict})

elif text_input:
    past_context = get_history()
    st.session_state.messages.append({"role": "user", "content": text_input})
    with st.chat_message("user"):
        st.markdown(text_input)

    with st.status("Step 1/2: Model A answering...", expanded=False) as status:
        gemini_init = call_gemini(
            f"Context: {st.session_state.firm_context}\nHistory:\n{past_context}\n"
            f"Question: {text_input}\nGive your independent answer/ranking concisely (under 80 words)."
        )
        status.update(label="Step 2/2: Model B critiquing & synthesizing...", state="running")

    groq_prompt = (
        f"Context: {st.session_state.firm_context}\nHistory:\n{past_context}\n"
        f"Question: {text_input}\nModel A said:\n{gemini_init}\n\n"
        "Critique Model A briefly against the firm's values and output concisely:\n"
        "1. **Key Debate Point** (1-2 sentences)\n"
        "2. **Final Best Answer**"
    )
    with st.chat_message("assistant"):
        final_verdict = st.write_stream(stream_groq(groq_prompt)) or ""

    status.update(label="Done", state="complete")
    st.session_state.messages.append({"role": "assistant", "content": final_verdict})
