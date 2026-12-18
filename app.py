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

GEMINI_MODELS = [
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.1-flash-lite", None),
    ("gemini-3.6-flash", "minimal"),
    ("gemini-3.8-flash", "low"),
    ("gemma-4-26b-a4b-it", None),
]
OPENROUTER_VISION_MODEL = "nvidia/nemotron-3.5-super-vl:free"
GROQ_MODEL = "openai/gpt-oss-120b"

ROLE_PRESETS = {
    "Commercial Law (Vac Scheme / Training Contract)": (
        "Commercial law firm (vacation scheme / training contract; partner- and associate-led "
        "deal and advisory teams). "
        "Core behaviours rewarded: commercial awareness and client focus, taking ownership and "
        "stepping up into stretch responsibilities with proportionate support/check-ins, "
        "coachability and openness to feedback, collegiate teamwork across trainees, associates, "
        "and partners, sound judgement on materiality (raising genuine legal, confidentiality, "
        "conflict, or deadline risks promptly rather than stalling on routine uncertainty), "
        "proactive expectation management, integrity, and attention to detail. "
        "Do NOT default to bureaucratic, ask-permission-first hesitation or overly defensive risk-aversion."
    ),
    "Management Consulting (Ownership & Stretch)": (
        "Management consulting / advisory (partner-led project teams). "
        "Core behaviours rewarded: ownership, stepping up into ambiguity, courage under stretch "
        "assignments, coachability (accepting challenge while asking for light guidance/check-ins), "
        "collaboration, and client impact. "
        "Do NOT assume a rigid, risk-averse, ask-permission-first hierarchy."
    ),
    "Investment Banking / Finance": (
        "Investment banking / corporate finance internship. "
        "Core behaviours rewarded: precision, accountability, commercial judgment, "
        "protecting the client/firm on material risk, strong work ethic, and team execution."
    ),
    "Custom": "",
}

SJT_GUARDRAIL = (
    "CRITICAL SJT RULE: Do NOT automatically treat 'ask for detailed expectations before committing' "
    "or 'defer to hierarchy' as the safest #1 answer. Judge what the *specific role, firm values, and "
    "section framing* actually reward. On stretch/autonomy scenarios, distinguish between: "
    "(a) refusing or stalling until total certainty is guaranteed, "
    "(b) stepping up with ownership and proportionate check-ins/support, and "
    "(c) diving in blindly while ignoring material risks (e.g., confidentiality, conflicts, client harm, "
    "or hard deadlines) or rejecting guidance."
)


def apply_preset():
    selected = st.session_state.role_preset
    if selected != "Custom":
        st.session_state.firm_context = ROLE_PRESETS[selected]


def call_openrouter(prompt, jpeg_bytes_list=None):
    if jpeg_bytes_list:
        content = [{"type": "text", "text": prompt}]
        for b in jpeg_bytes_list:
            b64 = base64.b64encode(b).decode("utf-8")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )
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


def call_step1(prompt, jpeg_bytes_list=None, status=None):
    contents = (
        [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in jpeg_bytes_list]
        + [prompt]
        if jpeg_bytes_list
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
            return call_openrouter(prompt, jpeg_bytes_list), OPENROUTER_VISION_MODEL
        except Exception as e:
            failures.append(f"{OPENROUTER_VISION_MODEL}: {type(e).__name__}: {str(e)[:160]}")

    raise RuntimeError("All Step 1 models failed:\n- " + "\n- ".join(failures))


def stream_groq(prompt):
    stream = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="medium",
        max_tokens=4096,
        temperature=0.25,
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
    return buf.getvalue()


def get_history():
    return "\n".join(
        f"{m['role'].upper()}: {(m.get('history_text') or m['content'])[:500]}"
        for m in st.session_state.messages[-6:]
    ) or "None yet."


st.title("SJT Debate Assistant")

if "role_preset" not in st.session_state:
    st.session_state.role_preset = "Commercial Law (Vac Scheme / Training Contract)"
if "firm_context" not in st.session_state:
    st.session_state.firm_context = ROLE_PRESETS[st.session_state.role_preset]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "cam_key" not in st.session_state:
    st.session_state.cam_key = 0

with st.sidebar:
    st.header("Assessment Context")
    st.selectbox(
        "Role archetype:",
        options=list(ROLE_PRESETS.keys()),
        key="role_preset",
        on_change=apply_preset,
    )
    st.text_area(
        "Firm name, exact core values & notes:",
        key="firm_context",
        height=170,
    )
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        for img_bytes in msg.get("images", []):
            st.image(img_bytes, width=260)
        if msg["content"]:
            st.markdown(msg["content"])
        if msg.get("caption"):
            st.caption(msg["caption"])

# Optional in-browser camera tucked into a collapsed expander
with st.expander("In-browser camera (optional — attaches to your next send)", expanded=False):
    cam_file = st.camera_input(
        "Snap directly without leaving browser",
        resolution="1080p",
        key=f"cam_{st.session_state.cam_key}",
    )
    send_cam_only = False
    if cam_file is not None:
        st.caption("Camera photo attached. Type in the chat bar below to send together, or tap below.")
        send_cam_only = st.button("Send camera photo only")

# Unified chat bar: type text, attach image(s), or both in one submission
submission = st.chat_input(
    "Type a question/note, attach photo(s), or both...",
    accept_file="multiple",
    file_type="image",
)

user_text = ""
all_files = []
cam_used = False
triggered = False

if submission is not None:
    user_text = (submission.text or "").strip()
    attached = list(submission.files or [])
    if cam_file is not None:
        all_files.append(cam_file)
        cam_used = True
    all_files.extend(attached)
    triggered = bool(user_text or all_files)
elif send_cam_only and cam_file is not None:
    all_files = [cam_file]
    cam_used = True
    triggered = True

if triggered:
    jpeg_bytes_list = []
    for f in all_files:
        try:
            jpeg_bytes_list.append(compress_image(f))
        except Exception as e:
            st.error(f"Could not read {getattr(f, 'name', 'image')}: {type(e).__name__}: {e}")
            st.stop()

    with st.chat_message("user"):
        for img_bytes in jpeg_bytes_list:
            st.image(img_bytes, width=260)
        if user_text:
            st.markdown(user_text)

    past_context = get_history()
    has_images = len(jpeg_bytes_list) > 0

    with st.status("Step 1/2: Model A answering...", expanded=False) as status:
        if has_images:
            note_block = f"USER NOTE / QUESTION: {user_text}\n\n" if user_text else ""
            prompt_a = (
                f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
                f"Recent Q&As:\n{past_context}\n\n"
                f"{SJT_GUARDRAIL}\n\n"
                f"{note_block}"
                "From the attached image(s), extract clearly:\n"
                "VALUE/COMPETENCY SIGNAL: (any section heading/intro framing + which core trait the scenario tests)\n"
                "Q: (exact scenario wording)\n"
                "OPTIONS (top to bottom, labeled A–E or all options shown verbatim, preserve qualifying words like "
                "'before you commit', 'if manageable', 'ask for some support')\n"
                "MODEL A: (your independent ranking from 1=most likely to last=least likely—or direct answer if the "
                "user asked a specific question—with 1 line of role-specific reasoning per option)"
            )
        else:
            prompt_a = (
                f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
                f"History:\n{past_context}\n\n"
                f"{SJT_GUARDRAIL}\n\n"
                f"Question/Follow-up: {user_text}\n"
                "Give your independent role-tailored answer/ranking concisely."
            )

        try:
            step1_res, model_used = call_step1(prompt_a, jpeg_bytes_list, status)
        except Exception as e:
            status.update(label="Step 1 failed", state="error", expanded=True)
            st.error(str(e))
            st.stop()
        status.update(label=f"Step 2/2: {GROQ_MODEL} critiquing {model_used}...", state="running")

    note_for_b = f"User note / question:\n{user_text}\n\n" if user_text else ""
    if has_images:
        groq_prompt = (
            f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
            f"Recent Q&As:\n{past_context}\n\n"
            f"{SJT_GUARDRAIL}\n\n"
            f"{note_for_b}"
            f"Extracted Question & Model A's take:\n{step1_res}\n\n"
            "Challenge Model A critically! Explicitly address any User note/question above, and check if "
            "Model A over-rewarded hesitation/seeking certainty before acting or failed to distinguish "
            "'owning a stretch with proportionate support' from ignoring material risks or refusing to step up. "
            "Judge strictly against the stated Firm/Role Context and the VALUE/COMPETENCY SIGNAL.\n\n"
            "Output concisely:\n"
            "1. **Key Debate Point** (1-2 sentences on where you disagree with/sharpen Model A for this role)\n"
            "2. **Final Best Answer** (numbered from 1 onward with the exact option letter and short text, plus 1 concise sentence per rank)"
        )
    else:
        groq_prompt = (
            f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
            f"History:\n{past_context}\n\n"
            f"{SJT_GUARDRAIL}\n\n"
            f"Question/Follow-up: {user_text}\n"
            f"Model A said:\n{step1_res}\n\n"
            "Critique Model A specifically against the stated role/values (do not default to generic "
            "risk-averse HR answers) and output concisely:\n"
            "1. **Key Debate Point** (1-2 sentences)\n"
            "2. **Final Best Answer**"
        )

    caption_text = f"Models used: {model_used} → {GROQ_MODEL}"
    try:
        with st.chat_message("assistant"):
            final_verdict = st.write_stream(stream_groq(groq_prompt)) or ""
            st.caption(caption_text)
    except Exception as e:
        status.update(label="Step 2 failed", state="error", expanded=True)
        st.error(f"Groq error ({type(e).__name__}): {e}")
        st.stop()

    status.update(label="Done", state="complete")

    if has_images:
        q_summary = step1_res.split("MODEL A:")[0].strip() if "MODEL A:" in step1_res else "[Image Question]"
        history_user = f"{user_text}\n{q_summary}".strip() if user_text else q_summary
    else:
        history_user = user_text

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_text,
            "history_text": history_user,
            "images": jpeg_bytes_list,
        }
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_verdict,
            "caption": caption_text,
        }
    )

    if cam_used:
        st.session_state.cam_key += 1
        st.rerun()
