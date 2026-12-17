import time
import streamlit as st
from google import genai
from google.genai import errors
from groq import Groq
from PIL import Image

st.set_page_config(page_title="SJT Dual-Model Chat", layout="centered")

# Initialize clients from Streamlit Secrets
gemini_client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
groq_client = Groq(api_key=st.secrets["GROQ_API_KEY"])

GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
GROQ_MODEL = "openai/gpt-oss-120b"


def call_gemini(contents):
    last_err = None
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                return gemini_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                ).text
            except errors.ServerError as e:
                last_err = e
                time.sleep(1.5)
    raise last_err


st.title("SJT Debate Assistant")

# Store context and chat history across questions
if "firm_context" not in st.session_state:
    st.session_state.firm_context = (
        "General Investment Banking / Finance internship. "
        "Key competencies: integrity, commercial awareness, ownership, teamwork, risk management."
    )
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar (tap the top-left arrow on mobile) to set firm values once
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

# Display past Q&As
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input options: Upload/take a photo OR type text
uploaded_file = st.file_uploader(
    "Snap or upload a photo of the question",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=False,
)
text_input = st.chat_input("Or paste/type a question or follow-up...")

if uploaded_file is not None:
    if st.button("Analyze Photo & Debate"):
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Question", use_container_width=True)

        # Build rolling memory of last 3 Q&As
        past_context = "\n".join(
            [f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-6:]]
        )

        with st.spinner("Gemini is reading the image & both models are debating..."):
            # Step 1: Gemini reads the image and gives its independent answer
            gemini_prompt = f"""
            Firm/Role Context: {st.session_state.firm_context}
            Previous Q&As for consistency:
            {past_context if past_context else "None yet."}

            First, transcribe the exact SJT/behavioural question and options from the image.
            Then give your independent answer (rank from Most to Least Effective if SJT) with concise reasoning.
            Format as:
            TRANSCRIPTION:
            [text]
            ANSWER:
            [your reasoning and ranking]
            """
            gemini_res = call_gemini([image, gemini_prompt])

            # Step 2: Groq (GPT-OSS-120B) independently answers + critiques Gemini using the transcription
            groq_prompt = f"""
            Firm/Role Context: {st.session_state.firm_context}
            Previous Q&As for consistency:
            {past_context if past_context else "None yet."}

            Below is the question transcribed from an image along with Model A's (Gemini) answer:
            {gemini_res}

            1. Give your own independent assessment of the question against the firm's values.
            2. Critique Model A's answer—point out where it might be over/under-indexing on risk, hierarchy, or commercial speed.
            """
            groq_res = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": groq_prompt}],
                temperature=0.3,
            ).choices[0].message.content

            # Step 3: Gemini synthesizes the debate into one final answer
            final_prompt = f"""
            Firm/Role Context: {st.session_state.firm_context}
            Question & Your Initial Answer: {gemini_res}
            Model B's Answer & Critique: {groq_res}

            Act as a Senior HR Assessor. Synthesize the debate and output cleanly:
            1. **Key Debate Point** (1-2 sentences on where the models disagreed/adjusted).
            2. **Final Best Answer** (clear, decisive ranking or response tailored to the firm).
            """
            final_verdict = call_gemini(final_prompt)

        # Save to chat history
        st.session_state.messages.append({"role": "user", "content": "[Image Question Uploaded]"})
        st.session_state.messages.append({"role": "assistant", "content": final_verdict})
        with st.chat_message("assistant"):
            st.markdown(final_verdict)

elif text_input:
    past_context = "\n".join(
        [f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-6:]]
    )
    st.session_state.messages.append({"role": "user", "content": text_input})
    with st.chat_message("user"):
        st.markdown(text_input)

    with st.spinner("Models are debating..."):
        gemini_init = call_gemini(
            f"Context: {st.session_state.firm_context}\nHistory: {past_context}\nQuestion: {text_input}\nAnswer concisely."
        )

        groq_crit = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{
                "role": "user",
                "content": f"Context: {st.session_state.firm_context}\nQuestion: {text_input}\nModel A said: {gemini_init}\nGive your view and critique Model A."
            }],
            temperature=0.3,
        ).choices[0].message.content

        final_verdict = call_gemini(
            f"Context: {st.session_state.firm_context}\nQuestion: {text_input}\nYour view: {gemini_init}\nModel B critique: {groq_crit}\nGive: 1. Key Debate Point, 2. Final Best Answer."
        )

    st.session_state.messages.append({"role": "assistant", "content": final_verdict})
    with st.chat_message("assistant"):
        st.markdown(final_verdict)
