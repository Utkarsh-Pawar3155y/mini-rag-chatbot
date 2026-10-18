"""
HR Policy Bot for Microsoft Teams
Bridges MS Teams messages to the existing FastAPI backend.
Features:
- Q&A with conversational context & source citations
- Interactive clickable action cards
- Ticket raising (Ask HR) directly from chat
- Full conversation history tracking & display
- Complete HR Dashboard (Pending tickets, Respond, Knowledge Base, Documents)
- Granular ticket resolution:
    * Save as General Policy (Global ChromaDB vector search)
    * Save as General HR Information (Global ChromaDB vector search)
    * Save as Employee Specific (Confidential, NOT shared globally)
    * Resolve Only (Do NOT save to Knowledge Base)
- Upload & Index New Policy PDFs directly from chat (via attachment 📎 or filepath)
- Deactivate / Activate items in the Knowledge Base
- Deactivate / Activate policy PDF documents (with ChromaDB sync)
- Seamless role switching between Employee and HR Admin
"""

import os
import json
import base64
import requests
from dotenv import load_dotenv

from botbuilder.core import (
    ActivityHandler,
    TurnContext,
    CardFactory,
    MessageFactory,
)
from botbuilder.schema import (
    Activity,
    ActivityTypes,
    HeroCard,
    CardAction,
    ActionTypes,
)

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

DEFAULT_EMPLOYEE = {"username": "employee@example.com", "password": "employee123"}
DEFAULT_HR = {"username": "hr@example.com", "password": "hr123"}


class HRPolicyBot(ActivityHandler):

    def __init__(self):
        super().__init__()
        self._tokens: dict[str, str] = {}           # conv_id -> jwt token
        self._roles: dict[str, str] = {}            # conv_id -> "Employee" or "HR"
        self._last_chat: dict[str, dict] = {}       # conv_id -> last Q&A details (for ticket raising)
        self._history: dict[str, list[dict]] = {}   # conv_id -> list of Q&A turns

    # ==================================================================
    # AUTHENTICATION HELPERS
    # ==================================================================

    def _login(self, conv_id: str, username: str, password: str) -> dict:
        """Authenticates with the backend and stores token and role."""
        resp = requests.post(
            f"{BACKEND_URL}/login",
            json={"username": username, "password": password},
            timeout=10,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Login failed: {resp.text}")

        data = resp.json()
        self._tokens[conv_id] = data["access_token"]
        user_obj = data.get("user") or {}
        role = user_obj.get("role") or data.get("role", "Employee")
        self._roles[conv_id] = role
        return data

    def _get_token(self, conv_id: str, role: str = "Employee") -> str:
        """Retrieves or refreshes token ensuring the requested role."""
        if conv_id in self._tokens and self._roles.get(conv_id) == role:
            return self._tokens[conv_id]

        creds = DEFAULT_HR if role == "HR" else DEFAULT_EMPLOYEE
        self._login(conv_id, creds["username"], creds["password"])
        return self._tokens[conv_id]

    def _api(self, method: str, path: str, conv_id: str, role: str = "Employee", **kwargs):
        """Dispatches an authenticated API request to the backend with automatic re-auth."""
        token = self._get_token(conv_id, role)
        headers = {"Authorization": f"Bearer {token}"}
        resp = getattr(requests, method)(
            f"{BACKEND_URL}{path}", headers=headers, timeout=60, **kwargs
        )
        if resp.status_code == 401:
            self._tokens.pop(conv_id, None)
            token = self._get_token(conv_id, role)
            headers = {"Authorization": f"Bearer {token}"}
            resp = getattr(requests, method)(
                f"{BACKEND_URL}{path}", headers=headers, timeout=60, **kwargs
            )
        return resp

    def _api_multipart(self, method: str, path: str, conv_id: str, role: str = "HR", files=None, data=None):
        """Dispatches multipart requests (for file uploads) with authentication."""
        token = self._get_token(conv_id, role)
        headers = {"Authorization": f"Bearer {token}"}
        resp = getattr(requests, method)(
            f"{BACKEND_URL}{path}", headers=headers, files=files, data=data, timeout=120
        )
        if resp.status_code == 401:
            self._tokens.pop(conv_id, None)
            token = self._get_token(conv_id, role)
            headers = {"Authorization": f"Bearer {token}"}
            resp = getattr(requests, method)(
                f"{BACKEND_URL}{path}", headers=headers, files=files, data=data, timeout=120
            )
        return resp

    # ==================================================================
    # CARD BUILDERS
    # ==================================================================

    def _make_buttons(self, button_list: list[tuple[str, str]]) -> list[CardAction]:
        """Creates clickable button actions (label, payload)."""
        return [
            CardAction(type=ActionTypes.im_back, title=label, value=value)
            for label, value in button_list
        ]

    def _card_message(self, text: str, buttons: list[tuple[str, str]]) -> Activity:
        """Wraps markdown text and clickable action buttons in a Hero Card."""
        card = HeroCard(
            buttons=self._make_buttons(buttons),
        )
        msg = MessageFactory.text(text)
        msg.attachments = [CardFactory.hero_card(card)]
        return msg

    # ==================================================================
    # MAIN MESSAGE ROUTING
    # ==================================================================

    async def on_message_activity(self, turn_context: TurnContext):
        conv_id = turn_context.activity.conversation.id

        # 1. Check for file attachment upload
        if turn_context.activity.attachments:
            for att in turn_context.activity.attachments:
                att_name = att.name or "uploaded_file"
                if att_name.lower().endswith(".pdf") or (att.content_type and "pdf" in att.content_type.lower()):
                    await self._cmd_hr_upload_attachment(turn_context, conv_id, att)
                    return
                else:
                    await turn_context.send_activity(self._card_message(
                        f"⚠️ **Unsupported File Format:** `{att_name}`\n\n"
                        "The HR Policy RAG system only indexes **PDF documents** (`.pdf`).\n"
                        "Please convert or export this file as a PDF and upload again.",
                        [("📤 Upload Policy PDF", "📤 Upload Policy PDF"), ("👔 HR Dashboard", "👔 HR Dashboard")]
                    ))
                    return

        text = (turn_context.activity.text or "").strip()
        if not text:
            await turn_context.send_activity("Please type a question or select an option below.")
            return

        t = text.lower()

        # 2. Deactivate / Delete commands (Document or Knowledge)
        for prefix in ("delete ", "deactivate ", "remove ", "🗑️ deactivate ", "🔴 deactivate "):
            if t.startswith(prefix):
                target_id = text[len(prefix):].strip()
                if target_id.startswith("doc_"):
                    await self._cmd_hr_deactivate_document(turn_context, conv_id, target_id)
                else:
                    await self._cmd_hr_deactivate_knowledge(turn_context, conv_id, target_id)
                return

        # 3. Activate commands (Document or Knowledge)
        for prefix in ("activate ", "✅ activate ", "🟢 activate "):
            if t.startswith(prefix):
                target_id = text[len(prefix):].strip()
                if target_id.startswith("doc_"):
                    await self._cmd_hr_activate_document(turn_context, conv_id, target_id)
                else:
                    await self._cmd_hr_activate_knowledge(turn_context, conv_id, target_id)
                return

        # 4. Final submission of ticket response with category
        if t.startswith("submit_respond "):
            await self._cmd_hr_submit_respond(turn_context, conv_id, text)
            return

        # 5. Respond initiation / command
        if t.startswith("respond ") or t.startswith("/respond "):
            await self._cmd_hr_respond(turn_context, conv_id, text)
            return

        # 6. Upload PDF command (by path or guide)
        if t in ("upload", "/upload", "upload pdf", "📤 upload policy pdf"):
            await self._cmd_hr_upload_guide(turn_context, conv_id)
            return

        if t.startswith("upload "):
            filepath = text[7:].strip().strip('"').strip("'")
            await self._cmd_hr_upload_filepath(turn_context, conv_id, filepath)
            return

        # 7. Navigation & standard commands
        if t in ("help", "/help", "📋 help"):
            await self._cmd_help(turn_context, conv_id)
        elif t in ("login hr", "/login hr", "🔐 login as hr"):
            await self._cmd_login_hr(turn_context, conv_id)
        elif t in ("login employee", "/login employee", "👤 login as employee"):
            await self._cmd_login_employee(turn_context, conv_id)
        elif t in ("raise ticket", "/ticket", "ask hr", "🎫 raise hr ticket"):
            await self._cmd_raise_ticket(turn_context, conv_id)
        elif t in ("my tickets", "/my tickets", "🎫 my tickets"):
            await self._cmd_my_tickets(turn_context, conv_id)
        elif t in ("new topic", "/reset", "reset", "🔄 new topic"):
            await self._cmd_reset(turn_context, conv_id)
        elif t in ("history", "/history", "chat history", "📜 view history", "📜 chat history"):
            await self._cmd_history(turn_context, conv_id)
        elif t in ("pending tickets", "/pending", "hr tickets", "📥 pending tickets"):
            await self._cmd_hr_pending_tickets(turn_context, conv_id)
        elif t in ("knowledge", "/knowledge", "kb", "📚 knowledge base"):
            await self._cmd_hr_knowledge(turn_context, conv_id)
        elif t in ("documents", "/documents", "docs", "📄 documents", "📄 policy documents"):
            await self._cmd_hr_documents(turn_context, conv_id)
        elif t in ("whoami", "/whoami"):
            await self._cmd_whoami(turn_context, conv_id)
        elif t in ("👔 hr dashboard", "hr dashboard"):
            await self._cmd_hr_dashboard(turn_context, conv_id)
        elif t in ("👤 employee menu", "employee menu"):
            await self._cmd_employee_menu(turn_context, conv_id)
        else:
            # Policy search & grounded Q&A
            await self._cmd_chat(turn_context, conv_id, text)

    # ==================================================================
    # WELCOME GREETING
    # ==================================================================

    async def on_members_added_activity(self, members_added, turn_context: TurnContext):
        for member in members_added:
            if member.id != turn_context.activity.recipient.id:
                welcome_text = (
                    "👋 **Welcome to the HR Policy Assistant!**\n\n"
                    "I can answer questions regarding company HR policies using multi-stage hybrid RAG.\n\n"
                    "✨ **What you can do:**\n"
                    "- Ask any policy question (e.g., *'What is the leave policy?'*)\n"
                    "- Raise an HR ticket if an answer is insufficient\n"
                    "- Check your previous questions with **View History**\n"
                    "- Switch to **HR Dashboard** to manage tickets, knowledge base & policy uploads"
                )
                msg = self._card_message(welcome_text, [
                    ("👤 Employee Menu", "👤 Employee Menu"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                    ("📋 Help", "📋 Help"),
                ])
                await turn_context.send_activity(msg)

    # ==================================================================
    # MENUS & NAVIGATION
    # ==================================================================

    async def _cmd_help(self, turn_context: TurnContext, conv_id: str):
        role = self._roles.get(conv_id, "Employee")
        text = (
            "## 📋 HR Policy Assistant Help\n\n"
            "**Current Active Role:** `" + role + "`\n\n"
            "### 💬 General Usage\n"
            "- Simply type any HR policy question to search official documents.\n"
            "- The assistant maintains conversation memory for contextual follow-up questions.\n\n"
            "### 👤 Employee Features\n"
            "- **🎫 Raise HR Ticket:** Escalates unanswered questions to HR staff.\n"
            "- **🎫 My Tickets:** Checks status and answers to your submitted requests.\n"
            "- **📜 View History:** Reviews recent conversation Q&A turns.\n"
            "- **🔄 New Topic:** Clears conversation memory to start fresh.\n\n"
            "### 👔 HR Admin Features\n"
            "- **📥 Pending Tickets:** View open employee escalation tickets.\n"
            "- **`respond REQ_ID | Answer`:** Reply to ticket with option to save as Policy, General Info, Employee Specific, or Resolve Only.\n"
            "- **📚 Knowledge Base:** Inspect, delete, or activate approved reusable HR Q&As.\n"
            "- **📤 Upload Policy PDF:** Upload new PDFs via paperclip (📎) or `upload path/to/policy.pdf`.\n"
            "- **📄 Policy Documents:** View registered policy PDF documents & version statuses.\n"
            "- **`deactivate doc_ID` / `activate doc_ID`:** Enable or disable whole policy PDFs in RAG."
        )
        buttons = [
            ("👤 Employee Menu", "👤 Employee Menu"),
            ("👔 HR Dashboard", "👔 HR Dashboard"),
            ("📜 View History", "📜 View History"),
        ]
        await turn_context.send_activity(self._card_message(text, buttons))

    async def _cmd_employee_menu(self, turn_context: TurnContext, conv_id: str):
        if self._roles.get(conv_id) != "Employee":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_EMPLOYEE["username"], DEFAULT_EMPLOYEE["password"])
            except Exception:
                pass

        text = (
            "## 👤 Employee Portal\n\n"
            "Logged in as **Employee** (`employee@example.com`)\n\n"
            "Ask any question directly in the chat, or select an option below:"
        )
        buttons = [
            ("🎫 My Tickets", "🎫 My Tickets"),
            ("📜 View History", "📜 View History"),
            ("🎫 Raise HR Ticket", "🎫 Raise HR Ticket"),
            ("🔄 New Topic", "🔄 New Topic"),
            ("👔 HR Dashboard", "👔 HR Dashboard"),
        ]
        await turn_context.send_activity(self._card_message(text, buttons))

    async def _cmd_hr_dashboard(self, turn_context: TurnContext, conv_id: str):
        try:
            self._tokens.pop(conv_id, None)
            self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
        except Exception as e:
            await turn_context.send_activity(f"❌ HR Login failed: {str(e)[:200]}")
            return

        text = (
            "## 👔 HR Admin Dashboard\n\n"
            "✅ Authenticated as **HR Admin** (`hr@example.com`)\n\n"
            "Select an administrative feature below:"
        )
        buttons = [
            ("📥 Pending Tickets", "📥 Pending Tickets"),
            ("📚 Knowledge Base", "📚 Knowledge Base"),
            ("📄 Policy Documents", "📄 Policy Documents"),
            ("📤 Upload Policy PDF", "📤 Upload Policy PDF"),
            ("👤 Employee Menu", "👤 Employee Menu"),
        ]
        await turn_context.send_activity(self._card_message(text, buttons))

    # ==================================================================
    # CHAT (RAG PIPELINE)
    # ==================================================================

    async def _cmd_chat(self, turn_context: TurnContext, conv_id: str, question: str):
        if conv_id not in self._tokens:
            try:
                self._login(conv_id, DEFAULT_EMPLOYEE["username"], DEFAULT_EMPLOYEE["password"])
            except Exception:
                pass

        await turn_context.send_activities([Activity(type=ActivityTypes.typing)])

        try:
            resp = self._api("post", "/chat", conv_id, json={"question": question})
            if resp.status_code != 200:
                await turn_context.send_activity(f"⚠️ Backend error (HTTP {resp.status_code})")
                return
            data = resp.json()
        except requests.exceptions.ConnectionError:
            await turn_context.send_activity(f"❌ Cannot connect to backend at `{BACKEND_URL}`. Ensure backend is running.")
            return
        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")
            return

        answer = data.get("answer", "No answer received.")
        status = data.get("status", "unknown")
        confidence = data.get("confidence_score", 0.0)
        sources = data.get("sources", [])

        # Store for ticket escalation
        self._last_chat[conv_id] = {
            "question": question,
            "search_query": data.get("search_query", ""),
            "retrieved_context": data.get("retrieved_context", ""),
            "sources": sources,
            "status": status,
        }

        # Store in conversation history
        history_list = self._history.setdefault(conv_id, [])
        history_list.append({
            "question": question,
            "answer": answer,
            "confidence": confidence,
            "status": status,
            "sources": sources,
        })
        if len(history_list) > 15:
            history_list.pop(0)

        # Build formatted card
        status_map = {"answered": "✅", "insufficient_context": "⚠️", "low_confidence": "🔶"}
        icon = status_map.get(status, "ℹ️")
        conf_pct = int(confidence * 100)
        bar = "█" * (conf_pct // 10) + "░" * (10 - conf_pct // 10)

        lines = [
            f"{icon} **Answer**\n\n{answer}\n",
            f"---\n📊 **Confidence:** {bar} {conf_pct}%"
        ]

        if sources:
            src_lines = []
            for s in sources[:5]:
                doc = s.get("document", s.get("source", "Unknown Policy"))
                page = s.get("page", "?")
                src_lines.append(f"  - 📄 {doc} (Page {page})")
            lines.append("📚 **Sources:**\n" + "\n".join(src_lines))

        card_text = "\n\n".join(lines)

        if status == "insufficient_context" or conf_pct < 40:
            buttons = [
                ("🎫 Raise HR Ticket", "🎫 Raise HR Ticket"),
                ("📜 View History", "📜 View History"),
                ("🔄 New Topic", "🔄 New Topic"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
            ]
        else:
            buttons = [
                ("📜 View History", "📜 View History"),
                ("🎫 My Tickets", "🎫 My Tickets"),
                ("🔄 New Topic", "🔄 New Topic"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
            ]

        await turn_context.send_activity(self._card_message(card_text, buttons))

    # ==================================================================
    # CONVERSATION HISTORY
    # ==================================================================

    async def _cmd_history(self, turn_context: TurnContext, conv_id: str):
        history = self._history.get(conv_id, [])
        if not history:
            text = (
                "📜 **Conversation History is empty.**\n\n"
                "Ask a question about HR policies to start building the conversation memory!"
            )
            buttons = [
                ("👤 Employee Menu", "👤 Employee Menu"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
            ]
            await turn_context.send_activity(self._card_message(text, buttons))
            return

        lines = [f"## 📜 Conversation History ({len(history)} turns)\n"]
        for idx, turn in enumerate(history, 1):
            status_emoji = "✅" if turn["status"] == "answered" else "⚠️"
            conf = int(turn["confidence"] * 100)
            lines.append(f"**Turn {idx}:** {status_emoji} *({conf}% conf)*")
            lines.append(f"> 👤 **Q:** {turn['question']}")
            ans_snippet = turn['answer'][:160].replace("\n", " ")
            if len(turn['answer']) > 160:
                ans_snippet += "..."
            lines.append(f"> 🤖 **A:** {ans_snippet}\n")

        buttons = [
            ("🔄 New Topic", "🔄 New Topic"),
            ("🎫 Raise HR Ticket", "🎫 Raise HR Ticket"),
            ("👤 Employee Menu", "👤 Employee Menu"),
            ("👔 HR Dashboard", "👔 HR Dashboard"),
        ]
        await turn_context.send_activity(self._card_message("\n".join(lines), buttons))

    # ==================================================================
    # RAISE TICKET
    # ==================================================================

    async def _cmd_raise_ticket(self, turn_context: TurnContext, conv_id: str):
        last = self._last_chat.get(conv_id)
        if not last:
            text = (
                "⚠️ **No question context to create a ticket for.**\n\n"
                "Please ask your HR question first. If the assistant cannot answer it satisfactorily, "
                "tap **Raise HR Ticket** to forward it to human HR."
            )
            await turn_context.send_activity(self._card_message(text, [
                ("👤 Employee Menu", "👤 Employee Menu"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
            ]))
            return

        try:
            if self._roles.get(conv_id) != "Employee":
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_EMPLOYEE["username"], DEFAULT_EMPLOYEE["password"])

            payload = {
                "question": last["question"],
                "search_query": last.get("search_query", ""),
                "retrieved_context": last.get("retrieved_context", ""),
                "sources": last.get("sources"),
            }

            resp = self._api("post", "/hr-requests", conv_id, role="Employee", json=payload)

            if resp.status_code == 200:
                ticket_data = resp.json().get("request", {})
                req_id = ticket_data.get("request_id", "REQ-NEW")
                text = (
                    f"✅ **HR Ticket Created Successfully!**\n\n"
                    f"- 🎫 **Ticket ID:** `{req_id}`\n"
                    f"- ❓ **Question:** {last['question']}\n"
                    f"- 📅 **Status:** `Pending`\n\n"
                    f"HR representatives have been notified. Once answered, you can view the response under **My Tickets**."
                )
                self._last_chat.pop(conv_id, None)
                await turn_context.send_activity(self._card_message(text, [
                    ("🎫 My Tickets", "🎫 My Tickets"),
                    ("📜 View History", "📜 View History"),
                    ("👤 Employee Menu", "👤 Employee Menu"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
            else:
                await turn_context.send_activity(f"⚠️ Failed to create ticket: {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error creating ticket: {str(e)[:300]}")

    # ==================================================================
    # MY TICKETS
    # ==================================================================

    async def _cmd_my_tickets(self, turn_context: TurnContext, conv_id: str):
        if self._roles.get(conv_id) != "Employee":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_EMPLOYEE["username"], DEFAULT_EMPLOYEE["password"])
            except Exception:
                pass

        try:
            resp = self._api("get", "/hr-requests", conv_id, role="Employee")
            if resp.status_code != 200:
                await turn_context.send_activity(f"⚠️ Error: {resp.text[:300]}")
                return

            tickets = resp.json().get("requests", [])
            if not tickets:
                text = "📭 **You have no HR tickets submitted yet.**\n\nAsk a question first, then tap **Raise HR Ticket** if you need support."
                await turn_context.send_activity(self._card_message(text, [
                    ("👤 Employee Menu", "👤 Employee Menu"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
                return

            lines = [f"## 🎫 Your HR Tickets ({len(tickets)})\n"]
            for t in tickets[:10]:
                s_icon = {"Pending": "🟡", "Resolved": "🟢", "In Progress": "🔵"}.get(t.get("status", ""), "⚪")
                lines.append(f"**{s_icon} `{t['request_id']}` — {t.get('status', 'Pending')}**")
                lines.append(f"> ❓ {t.get('question', '')[:100]}")
                if t.get("response"):
                    lines.append(f"> 💬 **HR Response:** {t['response'][:150]}")
                lines.append("")

            await turn_context.send_activity(self._card_message("\n".join(lines), [
                ("📜 View History", "📜 View History"),
                ("👤 Employee Menu", "👤 Employee Menu"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
            ]))

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # RESET
    # ==================================================================

    async def _cmd_reset(self, turn_context: TurnContext, conv_id: str):
        try:
            self._api("post", "/reset", conv_id)
            self._last_chat.pop(conv_id, None)
            self._history.pop(conv_id, None)
            text = "🔄 **Conversation Memory Cleared!**\n\nStarting a fresh topic. Ask me anything about HR policies."
            await turn_context.send_activity(self._card_message(text, [
                ("👤 Employee Menu", "👤 Employee Menu"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
                ("📋 Help", "📋 Help"),
            ]))
        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # LOGIN MANUAL SWITCH
    # ==================================================================

    async def _cmd_login_hr(self, turn_context: TurnContext, conv_id: str):
        await self._cmd_hr_dashboard(turn_context, conv_id)

    async def _cmd_login_employee(self, turn_context: TurnContext, conv_id: str):
        await self._cmd_employee_menu(turn_context, conv_id)

    async def _cmd_whoami(self, turn_context: TurnContext, conv_id: str):
        role = self._roles.get(conv_id, "Employee")
        icon = "👔" if role == "HR" else "👤"
        await turn_context.send_activity(self._card_message(
            f"{icon} Active Role: **{role}**",
            [("👤 Employee Menu", "👤 Employee Menu"), ("👔 HR Dashboard", "👔 HR Dashboard")]
        ))

    # ==================================================================
    # HR ADMIN: PENDING TICKETS
    # ==================================================================

    async def _cmd_hr_pending_tickets(self, turn_context: TurnContext, conv_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        try:
            resp = self._api("get", "/hr-requests?status_filter=Pending", conv_id, role="HR")
            if resp.status_code != 200:
                await turn_context.send_activity(f"⚠️ Error: {resp.text[:300]}")
                return

            tickets = resp.json().get("requests", [])
            if not tickets:
                text = "✅ **No pending tickets!** All employee requests are currently resolved."
                await turn_context.send_activity(self._card_message(text, [
                    ("📚 Knowledge Base", "📚 Knowledge Base"),
                    ("📄 Policy Documents", "📄 Policy Documents"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
                return

            lines = [f"## 📥 Pending HR Tickets ({len(tickets)})\n"]
            for t in tickets[:8]:
                lines.append(
                    f"🟡 **`{t['request_id']}`**\n"
                    f"> 👤 **Employee:** {t.get('employee_username', 'Employee')}\n"
                    f"> ❓ **Question:** {t.get('question', '')[:120]}\n"
                    f"> 📅 **Date:** {t.get('created_at', 'N/A')}\n"
                )

            lines.append("💡 **To respond**, type:\n`respond REQ_ID | Your answer here`")

            await turn_context.send_activity(self._card_message("\n".join(lines), [
                ("📚 Knowledge Base", "📚 Knowledge Base"),
                ("📄 Policy Documents", "📄 Policy Documents"),
                ("👔 HR Dashboard", "👔 HR Dashboard"),
            ]))

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: RESPOND TO TICKET (STEP 1: PARSE OR CHOOSE CATEGORY)
    # ==================================================================

    async def _cmd_hr_respond(self, turn_context: TurnContext, conv_id: str, text: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception:
                pass

        content = text.split(" ", 1)[1] if " " in text else ""
        if "|" not in content:
            await turn_context.send_activity(
                "⚠️ **Usage Format:** `respond REQ_ID | Your answer text`\n\n"
                "**Example:** `respond REQ-1EFCBDF0 | Pets are not permitted in the office.`\n"
                "*(You will be asked whether to save as Policy, HR Info, Employee Specific, or Resolve Only)*"
            )
            return

        parts = [p.strip() for p in content.split("|")]
        request_id = parts[0]
        response_text = parts[1]

        if not request_id or not response_text:
            await turn_context.send_activity("⚠️ Both ticket ID and response text are required.")
            return

        # Check if 3rd argument (category) was provided directly
        if len(parts) >= 3 and parts[2]:
            cat_input = parts[2].lower()
            if cat_input in ("nosave", "no_save", "none", "only", "ticket_only"):
                category = "nosave"
            elif cat_input in ("info", "general_info", "general_hr_info", "general_hr_information"):
                category = "general_hr_information"
            elif cat_input in ("employee_specific", "employee", "private", "confidential"):
                category = "employee_specific"
            else:
                category = "general_policy"

            # Execute directly
            await self._execute_ticket_response(turn_context, conv_id, request_id, response_text, category)
            return

        # No category was specified — prompt HR interactively with buttons!
        prompt_text = (
            f"## 🎫 Respond to `{request_id}`\n\n"
            f"💬 **Proposed Response:**\n> \"{response_text}\"\n\n"
            f"**Where should this answer be saved?**\n"
            f"- 🌐 **General Policy:** Shared globally & indexed into AI vector retrieval for everyone.\n"
            f"- ℹ️ **General HR Info:** Shared FAQ information & indexed for everyone.\n"
            f"- 🔒 **Employee Specific:** Confidential to this employee (NOT shared globally in vector search).\n"
            f"- ❌ **Resolve Only:** Closes the ticket without saving to the knowledge base."
        )

        buttons = [
            ("🌐 Save: General Policy", f"submit_respond {request_id} | {response_text} | general_policy"),
            ("ℹ️ Save: General HR Info", f"submit_respond {request_id} | {response_text} | general_hr_information"),
            ("🔒 Employee Specific (Private)", f"submit_respond {request_id} | {response_text} | employee_specific"),
            ("❌ Resolve Only (Don't Save)", f"submit_respond {request_id} | {response_text} | nosave"),
        ]

        await turn_context.send_activity(self._card_message(prompt_text, buttons))

    # ==================================================================
    # HR ADMIN: SUBMIT RESPONSE WITH CATEGORY (STEP 2: EXECUTION)
    # ==================================================================

    async def _cmd_hr_submit_respond(self, turn_context: TurnContext, conv_id: str, text: str):
        content = text[len("submit_respond "):].strip()
        parts = [p.strip() for p in content.split("|")]
        if len(parts) < 3:
            await turn_context.send_activity("⚠️ Invalid format for response submission.")
            return

        request_id = parts[0]
        response_text = parts[1]
        category = parts[2].lower()

        await self._execute_ticket_response(turn_context, conv_id, request_id, response_text, category)

    async def _execute_ticket_response(self, turn_context: TurnContext, conv_id: str, request_id: str, response_text: str, category: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception:
                pass

        save_as_kb = (category != "nosave")
        kb_type = category if save_as_kb else "general_policy"

        try:
            resp = self._api(
                "post", f"/hr-requests/{request_id}/respond", conv_id, role="HR",
                json={
                    "response": response_text,
                    "status": "Resolved",
                    "save_as_knowledge": save_as_kb,
                    "knowledge_type": kb_type
                },
            )

            if resp.status_code == 200:
                result = resp.json()

                if not save_as_kb:
                    kb_status_str = "❌ **Not Saved** (Resolved ticket only, knowledge base was not updated)"
                    search_vis_str = "None (ticket response sent only to the employee)"
                else:
                    cat_labels = {
                        "general_policy": "🌐 General Policy (Company Policy Document)",
                        "general_hr_information": "ℹ️ General HR Information (Company FAQ)",
                        "employee_specific": "🔒 Employee Specific (Confidential)",
                    }
                    cat_label = cat_labels.get(kb_type, kb_type)
                    kb_status_str = f"✅ **Saved to Knowledge Base**\n- **Category:** {cat_label}"

                    if kb_type == "employee_specific":
                        search_vis_str = "🔒 Confidential to this employee (Excluded from global AI vector search)"
                    else:
                        search_vis_str = "🟢 Indexed in ChromaDB vector database (Searchable by all employees)"

                card_text = (
                    f"✅ **Ticket `{request_id}` Resolved Successfully!**\n\n"
                    f"💬 **Submitted Response:**\n> \"{response_text}\"\n\n"
                    f"📚 **Knowledge Base & Privacy:**\n"
                    f"- {kb_status_str}\n"
                    f"- **AI Search Visibility:** {search_vis_str}\n\n"
                    f"📧 Employee has been notified."
                )

                await turn_context.send_activity(self._card_message(card_text, [
                    ("📥 Pending Tickets", "📥 Pending Tickets"),
                    ("📚 Knowledge Base", "📚 Knowledge Base"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
            elif resp.status_code == 404:
                await turn_context.send_activity(f"⚠️ Ticket `{request_id}` not found.")
            else:
                await turn_context.send_activity(f"⚠️ Error: {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: KNOWLEDGE BASE (VIEW & DELETE / ACTIVATE)
    # ==================================================================

    async def _cmd_hr_knowledge(self, turn_context: TurnContext, conv_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        try:
            resp = self._api("get", "/hr-knowledge", conv_id, role="HR")
            if resp.status_code != 200:
                await turn_context.send_activity(f"⚠️ Error: {resp.text[:300]}")
                return

            data = resp.json()
            items = data.get("knowledge") or data.get("knowledge_items") or []

            if not items:
                text = (
                    "📚 **HR Knowledge Base is empty.**\n\n"
                    "When HR responds to employee tickets with 'save_as_knowledge', items are indexed into vector search here."
                )
                await turn_context.send_activity(self._card_message(text, [
                    ("📥 Pending Tickets", "📥 Pending Tickets"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
                return

            approved_count = sum(1 for it in items if it.get("status") == "approved")
            lines = [
                f"## 📚 HR Knowledge Base ({approved_count} approved / {len(items)} total)\n",
                "🟢 Active in AI retrieval | 🔒 Employee specific | 🔴 Inactive\n"
            ]

            buttons: list[tuple[str, str]] = []

            for item in items[:6]:
                k_id = item.get("knowledge_id", "?")
                st = item.get("status", "approved")
                k_type = item.get("knowledge_type", "general_policy")

                if st == "inactive":
                    s_icon = "🔴"
                    type_str = "Inactive"
                elif k_type == "employee_specific":
                    s_icon = "🔒"
                    type_str = "Employee Specific (Private)"
                elif k_type == "general_hr_information":
                    s_icon = "ℹ️"
                    type_str = "General HR Info"
                else:
                    s_icon = "🟢"
                    type_str = "General Policy"

                lines.append(
                    f"{s_icon} **`{k_id}`** ({type_str})\n"
                    f"> **Q:** {item.get('question', '?')[:80]}\n"
                    f"> **A:** {item.get('answer', '?')[:90]}...\n"
                )

                if len(buttons) < 2:
                    if st == "approved":
                        buttons.append((f"🗑️ Deactivate {k_id}", f"deactivate {k_id}"))
                    else:
                        buttons.append((f"✅ Activate {k_id}", f"activate {k_id}"))

            lines.append("💡 **To remove/deactivate an item**, type:\n`deactivate know_ID` or tap button below.\n")
            lines.append("💡 **To re-activate an item**, type:\n`activate know_ID`")

            buttons.append(("👔 HR Dashboard", "👔 HR Dashboard"))
            buttons.append(("📥 Pending Tickets", "📥 Pending Tickets"))

            await turn_context.send_activity(self._card_message("\n".join(lines), buttons))

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: DEACTIVATE / REMOVE KNOWLEDGE ITEM
    # ==================================================================

    async def _cmd_hr_deactivate_knowledge(self, turn_context: TurnContext, conv_id: str, knowledge_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        knowledge_id = knowledge_id.strip()

        try:
            resp = self._api("delete", f"/hr-knowledge/{knowledge_id}", conv_id, role="HR")
            if resp.status_code == 200:
                card_text = (
                    f"🗑️ **Knowledge Item `{knowledge_id}` Deactivated / Removed!**\n\n"
                    f"- **Status:** `inactive`\n"
                    f"- **Vector Index:** Synced with ChromaDB (excluded from future policy queries)\n"
                    f"- Employees asking this question will now be referred back to HR."
                )
                buttons = [
                    (f"✅ Re-activate {knowledge_id}", f"activate {knowledge_id}"),
                    ("📚 Knowledge Base", "📚 Knowledge Base"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]
                await turn_context.send_activity(self._card_message(card_text, buttons))
            elif resp.status_code == 404:
                await turn_context.send_activity(self._card_message(
                    f"⚠️ Knowledge item `{knowledge_id}` not found.",
                    [("📚 Knowledge Base", "📚 Knowledge Base"), ("👔 HR Dashboard", "👔 HR Dashboard")]
                ))
            else:
                await turn_context.send_activity(f"⚠️ Error (HTTP {resp.status_code}): {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: ACTIVATE KNOWLEDGE ITEM
    # ==================================================================

    async def _cmd_hr_activate_knowledge(self, turn_context: TurnContext, conv_id: str, knowledge_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        knowledge_id = knowledge_id.strip()

        try:
            resp = self._api("post", f"/hr-knowledge/{knowledge_id}/activate", conv_id, role="HR")
            if resp.status_code == 200:
                card_text = (
                    f"✅ **Knowledge Item `{knowledge_id}` Re-activated!**\n\n"
                    f"- **Status:** `approved`\n"
                    f"- **Vector Index:** Synced with ChromaDB (participates in retrieval)\n"
                    f"- The AI chatbot will now use this answer for relevant employee questions."
                )
                buttons = [
                    (f"🗑️ Deactivate {knowledge_id}", f"deactivate {knowledge_id}"),
                    ("📚 Knowledge Base", "📚 Knowledge Base"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]
                await turn_context.send_activity(self._card_message(card_text, buttons))
            elif resp.status_code == 404:
                await turn_context.send_activity(self._card_message(
                    f"⚠️ Knowledge item `{knowledge_id}` not found.",
                    [("📚 Knowledge Base", "📚 Knowledge Base"), ("👔 HR Dashboard", "👔 HR Dashboard")]
                ))
            else:
                await turn_context.send_activity(f"⚠️ Error (HTTP {resp.status_code}): {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: POLICY DOCUMENTS (VIEW & DEACTIVATE / ACTIVATE)
    # ==================================================================

    async def _cmd_hr_documents(self, turn_context: TurnContext, conv_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        try:
            resp = self._api("get", "/documents", conv_id, role="HR")
            if resp.status_code != 200:
                await turn_context.send_activity(f"⚠️ Error: {resp.text[:300]}")
                return

            docs = resp.json().get("documents", [])
            if not docs:
                text = "📄 **No policy documents registered yet.**"
                await turn_context.send_activity(self._card_message(text, [
                    ("📤 Upload Policy PDF", "📤 Upload Policy PDF"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
                return

            active_count = sum(1 for d in docs if d.get("status") == "active")
            lines = [
                f"## 📄 Registered Policy Documents ({active_count} active / {len(docs)} total)\n",
                "🟢 Active documents participate in semantic RAG retrieval.\n🔴 Inactive documents are excluded.\n"
            ]

            buttons: list[tuple[str, str]] = [
                ("📤 Upload Policy PDF", "📤 Upload Policy PDF"),
            ]

            for d in docs[:6]:
                doc_id = d.get('document_id', '?')
                st = d.get('status', 'active')
                s_icon = "🟢" if st == "active" else "🔴"
                doc_name = d.get('document_name', 'Policy')
                lines.append(
                    f"{s_icon} **{doc_name}**\n"
                    f"> ID: `{doc_id}` · v{d.get('version', 1)} · Status: `{st}`\n"
                )

                if len(buttons) < 3:
                    if st == "active":
                        buttons.append((f"🔴 Deactivate {doc_id}", f"deactivate {doc_id}"))
                    else:
                        buttons.append((f"🟢 Activate {doc_id}", f"activate {doc_id}"))

            lines.append("💡 **To deactivate a document**, type:\n`deactivate doc_ID` or tap button below.\n")
            lines.append("💡 **To re-activate a document**, type:\n`activate doc_ID`")

            buttons.append(("👔 HR Dashboard", "👔 HR Dashboard"))

            await turn_context.send_activity(self._card_message("\n".join(lines), buttons))

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: DEACTIVATE POLICY DOCUMENT
    # ==================================================================

    async def _cmd_hr_deactivate_document(self, turn_context: TurnContext, conv_id: str, document_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        document_id = document_id.strip()

        try:
            resp = self._api("delete", f"/documents/{document_id}", conv_id, role="HR")
            if resp.status_code == 200:
                data = resp.json()
                doc_info = data.get("document", {})
                doc_name = doc_info.get("document_name", document_id)
                card_text = (
                    f"🔴 **Document `{doc_name}` Deactivated!**\n\n"
                    f"- **Document ID:** `{document_id}`\n"
                    f"- **Status:** `inactive`\n"
                    f"- **ChromaDB Sync:** All chunk embeddings marked `inactive` (excluded from semantic search)\n"
                    f"- Linked HR knowledge items flagged for review."
                )
                buttons = [
                    (f"🟢 Re-activate {document_id}", f"activate {document_id}"),
                    ("📄 Policy Documents", "📄 Policy Documents"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]
                await turn_context.send_activity(self._card_message(card_text, buttons))
            elif resp.status_code == 404:
                await turn_context.send_activity(self._card_message(
                    f"⚠️ Document `{document_id}` not found.",
                    [("📄 Policy Documents", "📄 Policy Documents"), ("👔 HR Dashboard", "👔 HR Dashboard")]
                ))
            else:
                await turn_context.send_activity(f"⚠️ Error (HTTP {resp.status_code}): {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: ACTIVATE POLICY DOCUMENT
    # ==================================================================

    async def _cmd_hr_activate_document(self, turn_context: TurnContext, conv_id: str, document_id: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception as e:
                await turn_context.send_activity(f"❌ HR authentication failed: {str(e)[:200]}")
                return

        document_id = document_id.strip()

        try:
            resp = self._api("post", f"/documents/{document_id}/activate", conv_id, role="HR")
            if resp.status_code == 200:
                data = resp.json()
                doc_info = data.get("document", {})
                doc_name = doc_info.get("document_name", document_id)
                card_text = (
                    f"🟢 **Document `{doc_name}` Re-activated!**\n\n"
                    f"- **Document ID:** `{document_id}`\n"
                    f"- **Status:** `active`\n"
                    f"- **ChromaDB Sync:** All chunk embeddings marked `active` (included in semantic retrieval)\n"
                    f"- Employees can now search and retrieve policies from this document."
                )
                buttons = [
                    (f"🔴 Deactivate {document_id}", f"deactivate {document_id}"),
                    ("📄 Policy Documents", "📄 Policy Documents"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]
                await turn_context.send_activity(self._card_message(card_text, buttons))
            elif resp.status_code == 404:
                await turn_context.send_activity(self._card_message(
                    f"⚠️ Document `{document_id}` not found.",
                    [("📄 Policy Documents", "📄 Policy Documents"), ("👔 HR Dashboard", "👔 HR Dashboard")]
                ))
            else:
                await turn_context.send_activity(f"⚠️ Error (HTTP {resp.status_code}): {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: UPLOAD POLICY PDF GUIDE
    # ==================================================================

    async def _cmd_hr_upload_guide(self, turn_context: TurnContext, conv_id: str):
        text = (
            "## 📤 Upload New Policy PDF\n\n"
            "You can upload and index a PDF policy into ChromaDB in two ways:\n\n"
            "1️⃣ **Attach PDF File Directly:**\n"
            "Click the paperclip (📎) icon in the chat input, select your PDF file, and send it.\n\n"
            "2️⃣ **Upload from Local Filepath:**\n"
            "Type:\n"
            "`upload backend\\data\\dbms.pdf`\n"
            "or\n"
            "`upload C:\\path\\to\\your_policy.pdf`\n\n"
            "✨ *The PDF will be automatically parsed, split into text chunks, embedded via SentenceTransformers, and indexed into ChromaDB.*"
        )
        buttons = [
            ("📄 Policy Documents", "📄 Policy Documents"),
            ("👔 HR Dashboard", "👔 HR Dashboard"),
        ]
        await turn_context.send_activity(self._card_message(text, buttons))

    # ==================================================================
    # HR ADMIN: UPLOAD VIA LOCAL FILEPATH
    # ==================================================================

    async def _cmd_hr_upload_filepath(self, turn_context: TurnContext, conv_id: str, filepath: str):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception:
                pass

        if not os.path.exists(filepath):
            await turn_context.send_activity(self._card_message(
                f"⚠️ File not found on disk:\n`{filepath}`\n\nPlease check the path and try again.",
                [("📤 Upload Policy PDF", "📤 Upload Policy PDF"), ("👔 HR Dashboard", "👔 HR Dashboard")]
            ))
            return

        if not filepath.lower().endswith(".pdf"):
            await turn_context.send_activity("⚠️ Only PDF files are supported for policy upload.")
            return

        await turn_context.send_activities([Activity(type=ActivityTypes.typing)])

        filename = os.path.basename(filepath)
        try:
            with open(filepath, "rb") as f:
                files = {"file": (filename, f, "application/pdf")}
                resp = self._api_multipart("post", "/upload", conv_id, role="HR", files=files)

            if resp.status_code == 200:
                data = resp.json()
                doc = data.get("document", {})
                card_text = (
                    f"✅ **Policy PDF Uploaded & Indexed Successfully!**\n\n"
                    f"- 📄 **Document Name:** {doc.get('document_name', filename)}\n"
                    f"- 🆔 **Document ID:** `{doc.get('document_id')}`\n"
                    f"- 🔢 **Version:** `{doc.get('version', 1)}`\n"
                    f"- 📦 **Chunks Indexed:** {data.get('chunks', 'N/A')}\n\n"
                    f"✨ *Text chunks and embeddings are now active in ChromaDB. Employees can immediately query this policy!*"
                )
                await turn_context.send_activity(self._card_message(card_text, [
                    ("📄 Policy Documents", "📄 Policy Documents"),
                    ("📚 Knowledge Base", "📚 Knowledge Base"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
            else:
                await turn_context.send_activity(f"⚠️ Upload failed (HTTP {resp.status_code}): {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error uploading file: {str(e)[:300]}")

    # ==================================================================
    # HR ADMIN: UPLOAD VIA ATTACHMENT (📎)
    # ==================================================================

    async def _cmd_hr_upload_attachment(self, turn_context: TurnContext, conv_id: str, attachment):
        if self._roles.get(conv_id) != "HR":
            try:
                self._tokens.pop(conv_id, None)
                self._login(conv_id, DEFAULT_HR["username"], DEFAULT_HR["password"])
            except Exception:
                pass

        filename = attachment.name or "uploaded_policy.pdf"
        await turn_context.send_activity(f"📥 Receiving `{filename}` and indexing into vector database...")
        await turn_context.send_activities([Activity(type=ActivityTypes.typing)])

        try:
            file_bytes = None
            att_url = getattr(attachment, "content_url", None)

            if att_url:
                if att_url.startswith("data:"):
                    # Data URL: data:application/pdf;base64,....
                    _, b64_data = att_url.split(",", 1)
                    file_bytes = base64.b64decode(b64_data)
                elif att_url.startswith("http"):
                    r_att = requests.get(att_url, timeout=60)
                    if r_att.status_code == 200:
                        file_bytes = r_att.content
                    else:
                        await turn_context.send_activity(f"⚠️ Failed to download attachment: HTTP {r_att.status_code}")
                        return

            if not file_bytes and getattr(attachment, "content", None):
                content = attachment.content
                if isinstance(content, bytes):
                    file_bytes = content
                elif isinstance(content, str):
                    try:
                        file_bytes = base64.b64decode(content)
                    except Exception:
                        file_bytes = content.encode("utf-8")

            if not file_bytes:
                await turn_context.send_activity("⚠️ Could not extract file contents from attachment.")
                return

            files = {"file": (filename, file_bytes, "application/pdf")}
            resp = self._api_multipart("post", "/upload", conv_id, role="HR", files=files)

            if resp.status_code == 200:
                data = resp.json()
                doc = data.get("document", {})
                card_text = (
                    f"✅ **Policy PDF Uploaded & Indexed Successfully!**\n\n"
                    f"- 📄 **Document Name:** {doc.get('document_name', filename)}\n"
                    f"- 🆔 **Document ID:** `{doc.get('document_id')}`\n"
                    f"- 🔢 **Version:** `{doc.get('version', 1)}`\n"
                    f"- 📦 **Chunks Indexed:** {data.get('chunks', 'N/A')}\n\n"
                    f"✨ *Text chunks and embeddings are now active in ChromaDB. Employees can immediately query this policy!*"
                )
                await turn_context.send_activity(self._card_message(card_text, [
                    ("📄 Policy Documents", "📄 Policy Documents"),
                    ("📚 Knowledge Base", "📚 Knowledge Base"),
                    ("👔 HR Dashboard", "👔 HR Dashboard"),
                ]))
            else:
                await turn_context.send_activity(f"⚠️ Upload failed (HTTP {resp.status_code}): {resp.text[:300]}")

        except Exception as e:
            await turn_context.send_activity(f"❌ Error processing attachment: {str(e)[:300]}")
