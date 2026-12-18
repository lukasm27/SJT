import base64
import io
import json
import re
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

# 20,000 ms (20s) per-model timeout so stalled endpoints fail over promptly
gemini_client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=20000),
)
groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"])
openrouter_key = st.secrets.get("OPENROUTER_API_KEY", "")

GEMINI_MODELS = [
    ("gemini-4-hydrogen", "low"),
    ("gemini-3.8-flash", "low"),
    ("gemini-3.6-flash", "minimal"),
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.1-flash-lite", None),
    ("gemma-4-26b-a4b-it", None),
]
OPENROUTER_VISION_MODEL = "nvidia/nemotron-3.5-super-vl:free"
GROQ_MODEL = "openai/gpt-oss-120b"

ROLE_PRESETS = {
    "Commercial Law (Vac Scheme / Training Contract)": (
        "Role: Commercial law firm (vacation scheme / training contract)."
    ),
    "Management Consulting": "Role: Management consulting / advisory.",
    "Investment Banking / Finance": (
        "Role: Investment banking / corporate finance internship."
    ),
    "Custom": "",
}

GROUNDING_RULE = (
    "1. Do NOT invent, fabricate, or put quotes around specific firm-branded slogans, "
    "policies, or named values unless they appear in Firm/Role Context or the image(s).\n"
    "2. DO evaluate answers using normal, realistic expectations for the stated role and "
    "sector. Do NOT penalize a strong answer merely because the user did not paste a values list.\n"
    "3. First identify the question type: (a) Preference / Strengths Ranking ('I prefer…', "
    "'I want…', 'most like me'), or (b) Situational Judgement ('What do you do?'). "
    "On preference/strengths rankings, do NOT mechanically favour hedged middle-ground statements "
    "that cap appetite for challenge or growth over clear positive alignment with the role."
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
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
    else:
        content = prompt

    payload = json.dumps(
        {
            "model": OPENROUTER_VISION_MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1200,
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


def _gemini_config(level):
    if not level:
        return None
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level)
    )


def call_primary(prompt, jpeg_bytes_list=None, status=None, label_prefix="Step 1/3"):
    contents = (
        [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in jpeg_bytes_list]
        + [prompt]
        if jpeg_bytes_list
        else prompt
    )
    failures = []

    for model_name, level in GEMINI_MODELS:
        if status:
            status.update(
                label=f"{label_prefix}: Trying {model_name}...", state="running"
            )
        try:
            resp = gemini_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=_gemini_config(level),
            )
            text = resp.text
            if not text:
                reason = getattr(
                    getattr(resp, "prompt_feedback", None), "block_reason", None
                )
                if not reason and resp.candidates:
                    reason = resp.candidates[0].finish_reason
                raise RuntimeError(f"empty response (reason: {reason})")
            return text, model_name
        except Exception as e:
            code = getattr(e, "code", None)
            if isinstance(e, errors.ClientError) and code in (401, 403):
                raise RuntimeError(
                    f"Gemini auth error ({code}) on {model_name}: {e}"
                ) from e
            msg = getattr(e, "message", str(e))
            failures.append(
                f"{model_name}: {type(e).__name__} ({code}) {str(msg)[:160]}"
            )

    if openrouter_key:
        if status:
            status.update(
                label="Google busy — trying OpenRouter fallback...", state="running"
            )
        try:
            return call_openrouter(prompt, jpeg_bytes_list), OPENROUTER_VISION_MODEL
        except Exception as e:
            failures.append(
                f"{OPENROUTER_VISION_MODEL}: {type(e).__name__}: {str(e)[:160]}"
            )

    raise RuntimeError("All primary models failed:\n- " + "\n- ".join(failures))


def stream_synthesis(prompt, used_model_holder):
    failures = []
    for model_name, level in GEMINI_MODELS:
        emitted = False
        try:
            stream = gemini_client.models.generate_content_stream(
                model=model_name,
                contents=prompt,
                config=_gemini_config(level),
            )
            for chunk in stream:
                txt = getattr(chunk, "text", None)
                if txt:
                    if not emitted:
                        used_model_holder["synth"] = model_name
                        emitted = True
                    yield txt
            if emitted:
                return
            failures.append(f"{model_name}: empty stream")
        except Exception as e:
            if emitted:
                raise
            code = getattr(e, "code", None)
            if isinstance(e, errors.ClientError) and code in (401, 403):
                raise RuntimeError(
                    f"Gemini auth error ({code}) on {model_name}: {e}"
                ) from e
            failures.append(f"{model_name}: {type(e).__name__} ({code})")

    if openrouter_key:
        used_model_holder["synth"] = OPENROUTER_VISION_MODEL
        yield call_openrouter(prompt)
        return

    raise RuntimeError("Synthesis failed:\n- " + "\n- ".join(failures))


def call_groq_blind(prompt):
    resp = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="low",
        max_tokens=2048,
        temperature=0.2,
        stream=False,
        extra_body={"include_reasoning": False},
    )
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Groq returned empty content")
    return text


def parse_step1(raw):
    parts = re.split(r"=+\s*MODEL[_\s]*A\s*=+", raw, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        q_block = re.sub(
            r"^=+\s*QUESTION\s*=+", "", parts[0].strip(), flags=re.IGNORECASE
        ).strip()
        return q_block, parts[1].strip()
    return raw.strip(), raw.strip()


def compress_image(file_obj, max_side=1280):
    img = ImageOps.exif_transpose(
        Image.open(io.BytesIO(file_obj.getvalue()))
    ).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def get_history():
    return (
        "\n".join(
            f"{m['role'].upper()}: {(m.get('history_text') or m['content'])[:500]}"
            for m in st.session_state.messages[-6:]
        )
        or "None yet."
    )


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
        "Role preset:",
        options=list(ROLE_PRESETS.keys()),
        key="role_preset",
        on_change=apply_preset,
    )
    st.text_area(
        "Firm name, exact published values & notes:",
        key="firm_context",
        height=170,
        placeholder="Paste the firm's actual values or competency framework here...",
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
        if msg.get("model_a") or msg.get("model_b"):
            with st.expander("See both independent model rankings", expanded=False):
                if msg.get("model_a"):
                    st.markdown(f"**Model A ({msg.get('model_a_name', 'Gemini')}):**\n\n{msg['model_a']}")
                if msg.get("model_b"):
                    st.markdown(f"**Model B ({GROQ_MODEL}):**\n\n{msg['model_b']}")
        if msg.get("caption"):
            st.caption(msg["caption"])

# Optional in-browser camera tucked into a collapsed expander
with st.expander(
    "In-browser camera (optional — attaches to your next send)", expanded=False
):
    cam_file = st.camera_input(
        "Snap directly without leaving browser",
        resolution="1080p",
        key=f"cam_{st.session_state.cam_key}",
    )
    send_cam_only = False
    if cam_file is not None:
        st.caption(
            "Camera photo attached. Type in the chat bar below to send together, or tap below."
        )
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
            st.error(
                f"Could not read {getattr(f, 'name', 'image')}: {type(e).__name__}: {e}"
            )
            st.stop()

    with st.chat_message("user"):
        for img_bytes in jpeg_bytes_list:
            st.image(img_bytes, width=260)
        if user_text:
            st.markdown(user_text)

    past_context = get_history()
    has_images = len(jpeg_bytes_list) > 0
    note_block = f"USER NOTE / QUESTION: {user_text}\n\n" if user_text else ""

    with st.status("Step 1/3: Reading & Model A answering...", expanded=False) as status:
        if has_images:
            prompt_a = (
                f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
                f"Recent Q&As:\n{past_context}\n\n"
                f"Rules:\n{GROUNDING_RULE}\n\n"
                f"{note_block}"
                "Extract the exact question from the image(s) and give your independent answer "
                "using these EXACT markers:\n"
                "===QUESTION===\n"
                "TYPE: [Preference/Strengths Ranking OR Situational Judgement]\n"
                "CONTEXT/HEADING: (firm name, section heading, or framing shown)\n"
                "Q: (exact scenario or prompt wording)\n"
                "OPTIONS:\n(verbatim, top to bottom, labeled A–E or matching labels shown)\n"
                "===MODEL_A===\n"
                "(your independent ranking 1=most likely/best to last=least likely—or direct "
                "answer if not a ranking question—with 1 short line of reasoning per item)"
            )
        else:
            prompt_a = (
                f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
                f"History:\n{past_context}\n\n"
                f"Rules:\n{GROUNDING_RULE}\n\n"
                f"Question/Follow-up: {user_text}\n"
                "Give your independent answer or ranking concisely."
            )

        try:
            raw_a, model_a_name = call_primary(
                prompt_a, jpeg_bytes_list, status, label_prefix="Step 1/3"
            )
        except Exception as e:
            status.update(label="Step 1 failed", state="error", expanded=True)
            st.error(str(e))
            st.stop()

        if has_images:
            question_block, model_a_answer = parse_step1(raw_a)
        else:
            question_block, model_a_answer = user_text, raw_a.strip()

        # Step 2: Model B answers BLIND (does NOT see Model A's answer)
        status.update(
            label=f"Step 2/3: {GROQ_MODEL} answering independently (blind)...",
            state="running",
        )
        prompt_b = (
            f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
            f"Recent Q&As:\n{past_context}\n\n"
            f"Rules:\n{GROUNDING_RULE}\n\n"
            f"{note_block}"
            f"Question:\n{question_block}\n\n"
            "Give your OWN independent ranking (1=most likely/best to last=least likely, "
            "or direct answer if not a ranking question) with 1 concise line of reasoning per item."
        )
        model_b_answer = ""
        try:
            model_b_answer = call_groq_blind(prompt_b)
        except Exception as e:
            model_b_answer = f"(Model B unavailable: {type(e).__name__}: {str(e)[:140]})"

        status.update(
            label="Step 3/3: Comparing both independent answers...", state="running"
        )

    # Step 3: Gemini compares BOTH independent answers and delivers the final call
    synth_prompt = (
        f"Firm/Role Context:\n{st.session_state.firm_context}\n\n"
        f"Recent Q&As:\n{past_context}\n\n"
        f"Rules:\n{GROUNDING_RULE}\n\n"
        f"{note_block}"
        f"Question:\n{question_block}\n\n"
        f"--- MODEL A (independent) ---\n{model_a_answer}\n\n"
        f"--- MODEL B (independent, blind) ---\n{model_b_answer}\n\n"
        "Act as an impartial senior assessor comparing two independent answers. "
        "Where Model A and Model B disagree, judge which reasoning is actually stronger for "
        "this role and question type. Explicitly watch for either model hedging toward a weak "
        "middle-ground option, over-penalizing ambition/initiative, or inventing unstated firm rules.\n\n"
        "Output concisely:\n"
        "1. **Key Debate Point** (1-2 sentences on where Model A and B agreed or split, and why the winner holds up better)\n"
        "2. **Final Best Answer** (ranked 1 to last with exact option letter, short quote, and 1 concise sentence per rank—or a direct answer if not a ranking question)"
    )

    synth_holder = {"synth": model_a_name}
    try:
        with st.chat_message("assistant"):
            final_verdict = st.write_stream(
                stream_synthesis(synth_prompt, synth_holder)
            ) or ""
            with st.expander("See both independent model rankings", expanded=False):
                st.markdown(f"**Model A ({model_a_name}):**\n\n{model_a_answer}")
                st.markdown(f"**Model B ({GROQ_MODEL}):**\n\n{model_b_answer}")
            caption_text = (
                f"Independent: {model_a_name} + {GROQ_MODEL} → Final: {synth_holder['synth']}"
            )
            st.caption(caption_text)
    except Exception as e:
        status.update(label="Step 3 failed", state="error", expanded=True)
        st.error(f"Synthesis error ({type(e).__name__}): {e}")
        st.stop()

    status.update(label="Done", state="complete")

    history_user = (
        f"{user_text}\n{question_block}".strip()
        if (has_images and user_text)
        else (question_block if has_images else user_text)
    )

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
            "model_a": model_a_answer,
            "model_a_name": model_a_name,
            "model_b": model_b_answer,
            "caption": caption_text,
        }
    )

    if cam_used:
        st.session_state.cam_key += 1
        st.rerun()
