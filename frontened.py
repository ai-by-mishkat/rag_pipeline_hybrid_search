
import httpx

from nicegui import ui

# ---------------- CONFIGURATION ----------------

API_URL = "http://127.0.0.1:8000/ask"

# ---------------- PAGE SETTINGS ----------------

ui.page_title("Hybrid RAG Assistant")

ui.colors(
    primary="#6366F1",
    secondary="#64748B",
    accent="#8B5CF6"
)

# ---------------- CUSTOM CSS ----------------

ui.add_head_html("""
<style>
body {
    background: #0f172a;
    color: white;
    font-family: Inter, Arial, sans-serif;
}

.chat-container {
    max-width: 900px;
    width: 100%;
    margin: auto;
}

.user-message {
    background: #4f46e5;
    color: white;
    padding: 13px 18px;
    border-radius: 18px 18px 4px 18px;
    max-width: 80%;
    margin-left: auto;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.ai-message {
    background: #1e293b;
    color: #e2e8f0;
    padding: 15px 18px;
    border-radius: 18px 18px 18px 4px;
    max-width: 85%;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.context-box {
    background: #111827;
    color: #94a3b8;
    padding: 12px;
    border-radius: 10px;
    font-size: 12px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

</style>
""")

# ---------------- HEADER ----------------

with ui.column().classes("w-full items-center pt-8"):

    with ui.row().classes("items-center gap-3"):
        ui.icon("auto_awesome", size="40px", color="#818cf8")

        ui.label("Hybrid RAG Assistant").classes(
            "text-3xl font-bold text-white"
        )

    ui.label(
        "Ask questions and get answers from your PDF documents"
    ).classes("text-slate-400 text-sm")


# ---------------- CHAT AREA ----------------

with ui.column().classes("chat-container px-4 pt-8"):

    chat_area = ui.column().classes(
        "w-full gap-4"
    )

    loading = ui.row().classes(
        "w-full justify-center"
    )

    with loading:
        ui.spinner(size="lg", color="primary")
        ui.label("Searching your documents...").classes(
            "text-slate-400"
        )

    loading.set_visibility(False)


# ---------------- MESSAGE FUNCTIONS ----------------

def add_user_message(message):

    with chat_area:
        with ui.row().classes("w-full justify-end"):
            ui.label(message).classes("user-message")


def add_ai_message(answer, context=""):

    with chat_area:

        with ui.row().classes("w-full justify-start"):
            with ui.column().classes("gap-2 max-w-full"):

                ui.label("AI Assistant").classes(
                    "text-indigo-400 text-xs font-bold"
                )

                ui.label(answer).classes("ai-message")

                if context:

                    with ui.expansion(
                        "View retrieved PDF context",
                        icon="description"
                    ).classes("w-full text-slate-300"):

                        ui.label(context).classes(
                            "context-box w-full"
                        )


# ---------------- ASK QUESTION ----------------

async def ask_question():

    question = question_input.value.strip()

    if not question:
        ui.notify(
            "Please enter a question.",
            type="warning"
        )
        return

    question_input.set_value("")

    add_user_message(question)

    loading.set_visibility(True)
    send_button.disable()

    try:

        async with httpx.AsyncClient(timeout=180.0) as client:

            response = await client.post(
                API_URL,
                json={"question": question}
            )

            response.raise_for_status()

            data = response.json()

        answer = data.get(
            "answer",
            "No answer was returned."
        )

        context = data.get("context", "")

        add_ai_message(answer, context)

    except httpx.ConnectError:

        add_ai_message(
            "Unable to connect to the RAG backend. "
            "Please start your FastAPI server first."
        )

    except httpx.HTTPStatusError as error:

        add_ai_message(
            f"Backend error: {error.response.text}"
        )

    except Exception as error:

        add_ai_message(
            f"Something went wrong: {str(error)}"
        )

    finally:

        loading.set_visibility(False)
        send_button.enable()


# ---------------- INPUT AREA ----------------

with ui.column().classes(
    "chat-container w-full px-4 pb-8 pt-4"
):

    with ui.row().classes(
        "w-full items-center gap-2"
    ):

        question_input = ui.input(
            placeholder="Ask anything about your PDF documents..."
        ).classes("flex-grow").props(
            "outlined dark rounded-lg"
        )

        question_input.on(
            "keydown.enter",
            lambda: ask_question()
        )

        send_button = ui.button(
            icon="send",
            on_click=ask_question
        ).props(
            "round color=primary"
        )

    ui.label(
        "Answers are generated using your PDF documents."
    ).classes(
        "text-xs text-slate-500 text-center w-full"
    )


# ---------------- CLEAR CHAT ----------------

def clear_chat():

    chat_area.clear()

    ui.notify(
        "Chat cleared.",
        type="positive"
    )


with ui.row().classes(
    "chat-container w-full justify-end px-4"
):

    ui.button(
        "Clear chat",
        icon="delete_outline",
        on_click=clear_chat
    ).props(
        "flat color=grey"
    )


# ---------------- RUN APPLICATION ----------------

ui.run(
    host="127.0.0.1",
    port=8080,
    title="Hybrid RAG Assistant",
    reload=False
)
