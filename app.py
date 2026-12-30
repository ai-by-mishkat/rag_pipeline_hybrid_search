
import os
import json
import time
from datetime import datetime

import streamlit as st
import httpx


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Nexus AI | Hybrid RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

ASK_ENDPOINT = f"{API_URL}/ask"
HEALTH_ENDPOINT = f"{API_URL}/health"

REQUEST_TIMEOUT = 120


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main application */
    .stApp {
        background-color: #0e1117;
    }

    /* Main title */
    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 15px;
        color: #aab4c3;
        margin-bottom: 25px;
    }

    /* Status card */
    .status-card {
        background: #19212d;
        border: 1px solid #303b4b;
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 15px;
    }

    /* Feature cards */
    .feature-card {
        background: #19212d;
        border: 1px solid #303b4b;
        border-radius: 12px;
        padding: 18px;
        min-height: 120px;
    }

    .feature-title {
        font-size: 16px;
        font-weight: 700;
        color: #ffffff;
    }

    .feature-description {
        font-size: 13px;
        color: #aab4c3;
        margin-top: 8px;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        border: 1px solid #303b4b;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 12px;
    }

    /* Buttons */
    .stButton button {
        border-radius: 8px;
        font-weight: 600;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111722;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #778397;
        font-size: 12px;
        padding: 25px 0 10px 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_status" not in st.session_state:
    st.session_state.api_status = None

if "total_questions" not in st.session_state:
    st.session_state.total_questions = 0


# ============================================================
# 5. API HEALTH CHECK
# ============================================================

def check_api_health():

    try:
        response = httpx.get(
            HEALTH_ENDPOINT,
            timeout=10
        )

        if response.status_code == 200:
            return True

        return False

    except httpx.RequestError:
        return False


# ============================================================
# 6. ASK QUESTION FUNCTION
# ============================================================

def ask_question(question):

    payload = {
        "question": question
    }

    try:

        start_time = time.time()

        response = httpx.post(
            ASK_ENDPOINT,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        elapsed_time = time.time() - start_time

        response.raise_for_status()

        data = response.json()

        answer = data.get(
            "answer",
            "The API did not return an answer."
        )

        context = data.get(
            "context",
            ""
        )

        return {
            "success": True,
            "answer": answer,
            "context": context,
            "response_time": round(elapsed_time, 2)
        }

    except httpx.TimeoutException:

        return {
            "success": False,
            "error": "The request timed out. Please try again."
        }

    except httpx.HTTPStatusError as error:

        return {
            "success": False,
            "error": (
                f"API error: HTTP {error.response.status_code}"
            )
        }

    except httpx.RequestError:

        return {
            "success": False,
            "error": (
                "Cannot connect to the FastAPI backend. "
                "Please check whether the backend is running."
            )
        }

    except (ValueError, json.JSONDecodeError):

        return {
            "success": False,
            "error": "The API returned an invalid JSON response."
        }


# ============================================================
# 7. EXPORT CONVERSATION
# ============================================================

def export_conversation():

    export_data = {
        "application": "Nexus AI Hybrid RAG Assistant",
        "exported_at": datetime.now().isoformat(),
        "messages": st.session_state.messages
    }

    return json.dumps(
        export_data,
        indent=4,
        ensure_ascii=False
    )


def export_as_text():

    output = [
        "NEXUS AI - HYBRID RAG ASSISTANT",
        f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 55,
        ""
    ]

    for message in st.session_state.messages:

        role = message["role"].upper()

        output.append(f"{role}:")
        output.append(message["content"])
        output.append("")
        output.append("-" * 55)

    return "\n".join(output)


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:15px 0;">
            <div style="font-size:45px;">🤖</div>
            <h2 style="color:white;">Nexus AI</h2>
            <p style="color:#aab4c3; font-size:13px;">
                Advanced Hybrid RAG System
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("System Status")

    if st.button(
        "Check Backend Connection",
        use_container_width=True
    ):

        st.session_state.api_status = check_api_health()

    if st.session_state.api_status is True:

        st.success("Backend connected")

    elif st.session_state.api_status is False:

        st.error("Backend unavailable")

    else:

        st.info("Connection not checked yet")

    st.caption(f"API: {API_URL}")

    st.divider()

    st.subheader("Conversation")

    st.metric(
        "Questions asked",
        st.session_state.total_questions
    )

    if st.button(
        "New Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.total_questions = 0

        st.rerun()

    st.divider()

    st.subheader("Export Chat")

    if st.session_state.messages:

        st.download_button(
            label="Download as JSON",
            data=export_conversation(),
            file_name="nexus_ai_conversation.json",
            mime="application/json",
            use_container_width=True
        )

        st.download_button(
            label="Download as TXT",
            data=export_as_text(),
            file_name="nexus_ai_conversation.txt",
            mime="text/plain",
            use_container_width=True
        )

    else:

        st.caption("Your conversation will appear here.")

    st.divider()

    st.markdown(
        """
        **Technology Stack**

        - Python
        - LangChain
        - ChromaDB
        - BM25 Retrieval
        - Hugging Face Embeddings
        - Multi-Query Retrieval
        - FlashRank Reranking
        - Groq LLM
        - FastAPI
        - Streamlit
        """
    )

    st.divider()

    st.caption("Nexus AI | Hybrid RAG Project")


# ============================================================
# 9. MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        🤖 Nexus AI Assistant
    </div>

    <div class="subtitle">
        Intelligent PDF Question Answering powered by
        Advanced Hybrid Retrieval-Augmented Generation.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 10. FEATURE CARDS
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">
                🔍 Hybrid Search
            </div>
            <div class="feature-description">
                Combines semantic vector search and
                keyword-based BM25 retrieval.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">
                ⚡ Intelligent Reranking
            </div>
            <div class="feature-description">
                Uses Multi-Query Retrieval and FlashRank
                to improve relevant document selection.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-title">
                📚 PDF Knowledge Base
            </div>
            <div class="feature-description">
                Answers questions using the documents
                indexed in your RAG pipeline.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# ============================================================
# 11. EXAMPLE QUESTIONS
# ============================================================

st.subheader("💡 Example Questions")

example_questions = [
    "What are the customer support guidelines?",
    "Explain the employee handbook policies.",
    "What is the company expense reimbursement policy?",
    "What are the IT security requirements?"
]

example_columns = st.columns(2)

selected_question = None

for index, question in enumerate(example_questions):

    with example_columns[index % 2]:

        if st.button(
            question,
            key=f"example_{index}",
            use_container_width=True
        ):

            selected_question = question


st.divider()


# ============================================================
# 12. DISPLAY CHAT HISTORY
# ============================================================

st.subheader("💬 Chat with Nexus AI")

for index, message in enumerate(st.session_state.messages):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if message.get("response_time") is not None:

                st.caption(
                    f"Response time: "
                    f"{message['response_time']} seconds"
                )

            context = message.get("context", "")

            if context:

                with st.expander("📄 View Retrieved Context"):

                    st.text(context)


# ============================================================
# 13. QUESTION INPUT
# ============================================================

user_question = st.chat_input(
    "Ask anything about your PDF documents..."
)

if selected_question:

    user_question = selected_question


# ============================================================
# 14. PROCESS QUESTION
# ============================================================

if user_question:

    user_question = user_question.strip()

    if not user_question:

        st.warning("Please enter a valid question.")

    else:

        # Display user message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):

            st.markdown(user_question)

        # Generate assistant response
        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating your answer..."
            ):

                result = ask_question(user_question)

            if result["success"]:

                answer = result["answer"]
                context = result["context"]
                response_time = result["response_time"]

                st.markdown(answer)

                st.caption(
                    f"Response time: {response_time} seconds"
                )

                if context:

                    with st.expander(
                        "📄 View Retrieved Context"
                    ):

                        st.text(context)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "context": context,
                        "response_time": response_time
                    }
                )

                st.session_state.total_questions += 1

            else:

                error_message = result["error"]

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "context": "",
                        "response_time": None
                    }
                )


# ============================================================
# 15. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        Nexus AI | Advanced Hybrid RAG System
        <br>
        Powered by Streamlit, FastAPI and LangChain
        <br>
        Answers are generated from the configured document knowledge base.
    </div>
    """,
    unsafe_allow_html=True
)
