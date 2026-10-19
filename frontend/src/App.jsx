import { useState, useEffect, useRef } from "react";
import "./App.css";

const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  "https://mini-rag-chatbot-production-571b.up.railway.app";

function App() {
  // Theme state: dark / light
  const [theme, setTheme] = useState(
    localStorage.getItem("hr_theme") || "light"
  );

  // Auth state
  const [token, setToken] = useState(localStorage.getItem("token") || "");
  const [user, setUser] = useState(
    JSON.parse(localStorage.getItem("user") || "null")
  );

  // Login form state
  const [loginUsername, setLoginUsername] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginError, setLoginError] = useState("");
  const [loggingIn, setLoggingIn] = useState(false);

  // Navigation view: "chat" | "requests" | "policies" | "admin"
  const [activeView, setActiveView] = useState("chat");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  // Chat & Conversation state
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [historyItems, setHistoryItems] = useState([
    { id: "h1", text: "Can i bring my family to office?", time: "Today" },
    { id: "h2", text: "What is the telecommuting and remote work policy?", time: "Today" },
    { id: "h3", text: "How do I claim internet expense reimbursements?", time: "Yesterday" },
    { id: "h4", text: "What is the bereavement leave policy?", time: "7 days" },
  ]);

  // Main app data
  const [documents, setDocuments] = useState([]);
  const [hrRequests, setHrRequests] = useState([]);
  const [hrKnowledgeList, setHrKnowledgeList] = useState([]);
  const [statusMessage, setStatusMessage] = useState("");
  const [uploading, setUploading] = useState(false);

  // Ask HR ticket state
  const [submittingTicket, setSubmittingTicket] = useState(false);
  const [ticketSuccessMsg, setTicketSuccessMsg] = useState("");

  // HR Respond modal state
  const [selectedTicket, setSelectedTicket] = useState(null);
  const [hrAnswerText, setHrAnswerText] = useState("");
  const [hrStatusChoice, setHrStatusChoice] = useState("Resolved");
  const [saveAsKnowledge, setSaveAsKnowledge] = useState(true);
  const [knowledgeTypeChoice, setKnowledgeTypeChoice] = useState("general_policy");
  const [respondingToTicket, setRespondingToTicket] = useState(false);
  const [downloadingId, setDownloadingId] = useState(null);

  const chatEndRef = useRef(null);

  const authHeaders = {
    Authorization: `Bearer ${token}`,
  };

  // Toggle Theme
  const toggleTheme = () => {
    const nextTheme = theme === "light" ? "dark" : "light";
    setTheme(nextTheme);
    localStorage.setItem("hr_theme", nextTheme);
  };

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Logout
  const handleLogout = () => {
    setToken("");
    setUser(null);
    localStorage.removeItem("token");
    localStorage.removeItem("user");
    setQuestion("");
    setMessages([]);
    setStatusMessage("");
    setDocuments([]);
    setHrRequests([]);
    setHrKnowledgeList([]);
    setSelectedTicket(null);
  };

  // Login
  const handleLogin = async (e) => {
    if (e) e.preventDefault();
    if (!loginUsername.trim() || !loginPassword.trim()) {
      setLoginError("Please enter both username and password.");
      return;
    }

    setLoggingIn(true);
    setLoginError("");

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 12000);

    try {
      const res = await fetch(`${API_BASE}/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: loginUsername.trim(),
          password: loginPassword,
        }),
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      const data = await res.json();
      if (res.ok) {
        setToken(data.access_token);
        setUser(data.user);
        localStorage.setItem("token", data.access_token);
        localStorage.setItem("user", JSON.stringify(data.user));
        setLoginUsername("");
        setLoginPassword("");
        setActiveView("chat");
      } else {
        setLoginError(data.detail || "Invalid credentials.");
      }
    } catch (error) {
      clearTimeout(timeoutId);
      console.error("Login error:", error);
      if (error.name === "AbortError") {
        setLoginError("Backend connection timed out. Railway container is currently deploying or starting up. Please check your Railway dashboard.");
      } else {
        setLoginError("Could not connect to backend server. Please check Railway deployment status.");
      }
    } finally {
      setLoggingIn(false);
    }
  };

  const quickLogin = (username, password) => {
    setLoginUsername(username);
    setLoginPassword(password);
  };

  // Fetch Documents
  const fetchDocuments = async () => {
    if (!token) return;
    try {
      const res = await fetch(`${API_BASE}/documents`, {
        headers: authHeaders,
      });
      if (res.status === 401) {
        handleLogout();
        return;
      }
      if (res.ok) {
        const data = await res.json();
        setDocuments(data.documents || []);
      }
    } catch (error) {
      console.error("Failed to fetch documents:", error);
    }
  };

  // Fetch HR Requests
  const fetchHrRequests = async () => {
    if (!token) return;
    try {
      const res = await fetch(`${API_BASE}/hr-requests`, {
        headers: authHeaders,
      });
      if (res.status === 401) {
        handleLogout();
        return;
      }
      if (res.ok) {
        const data = await res.json();
        setHrRequests(data.requests || []);
      }
    } catch (error) {
      console.error("Failed to fetch HR requests:", error);
    }
  };

  // Fetch HR Knowledge
  const fetchHrKnowledge = async () => {
    if (!token || user?.role !== "HR") return;
    try {
      const res = await fetch(`${API_BASE}/hr-knowledge`, {
        headers: authHeaders,
      });
      if (res.status === 401) {
        handleLogout();
        return;
      }
      if (res.ok) {
        const data = await res.json();
        setHrKnowledgeList(data.knowledge || []);
      }
    } catch (error) {
      console.error("Failed to fetch HR knowledge:", error);
    }
  };

  useEffect(() => {
    if (token) {
      fetchDocuments();
      fetchHrRequests();
      if (user?.role === "HR") {
        fetchHrKnowledge();
      }
    }
  }, [token, user]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Ask Question / Chat
  const handleAskQuestion = async (customQ) => {
    const qToSend = (typeof customQ === "string" ? customQ : question).trim();
    if (!qToSend) return;

    setActiveView("chat");
    setQuestion("");
    setTicketSuccessMsg("");

    const userMsg = { sender: "user", text: qToSend, timestamp: new Date().toLocaleTimeString() };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    // Add to sidebar history if new
    setHistoryItems((prev) => {
      if (!prev.some((h) => h.text.toLowerCase() === qToSend.toLowerCase())) {
        return [{ id: `h_${Date.now()}`, text: qToSend, time: "Today" }, ...prev];
      }
      return prev;
    });

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders,
        },
        body: JSON.stringify({
          question: qToSend,
        }),
      });

      if (res.status === 401) {
        handleLogout();
        return;
      }

      const data = await res.json();
      const botMsg = {
        sender: "bot",
        originalQuestion: qToSend,
        answer: data.answer || "No response received.",
        status: data.status || "answered",
        confidence: data.confidence_score,
        sources: data.sources || [],
        searchQuery: data.search_query,
        retrievedContext: data.retrieved_context,
        timestamp: new Date().toLocaleTimeString(),
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (error) {
      console.error(error);
      const errMsg = {
        sender: "bot",
        originalQuestion: qToSend,
        answer: "Could not connect to the backend service. Please verify your connection.",
        status: "service_unavailable",
        confidence: 0,
        sources: [],
        timestamp: new Date().toLocaleTimeString(),
      };
      setMessages((prev) => [...prev, errMsg]);
    } finally {
      setLoading(false);
    }
  };

  // Submit HR Ticket from chat
  const handleAskHR = async (botMsg) => {
    if (!botMsg) return;
    setSubmittingTicket(true);

    try {
      const res = await fetch(`${API_BASE}/hr-requests`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders,
        },
        body: JSON.stringify({
          question: botMsg.originalQuestion,
          search_query: botMsg.searchQuery || botMsg.originalQuestion,
          retrieved_context: botMsg.retrievedContext || "",
          sources: botMsg.sources || [],
        }),
      });

      const data = await res.json();
      if (res.ok) {
        setTicketSuccessMsg(
          `✅ Ticket #${data.request.request_id} submitted to HR. Track status in 'My Requests'.`
        );
        fetchHrRequests();
      } else {
        alert(data.detail || "Could not submit HR ticket.");
      }
    } catch (error) {
      console.error(error);
      alert("Failed to submit request to HR.");
    } finally {
      setSubmittingTicket(false);
    }
  };

  // HR Responds to ticket
  const submitHRResponse = async (e) => {
    if (e) e.preventDefault();
    if (!selectedTicket || !hrAnswerText.trim()) return;

    setRespondingToTicket(true);
    try {
      const res = await fetch(
        `${API_BASE}/hr-requests/${selectedTicket.request_id}/respond`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...authHeaders,
          },
          body: JSON.stringify({
            response: hrAnswerText.trim(),
            status: hrStatusChoice,
            save_as_knowledge: saveAsKnowledge,
            knowledge_type: knowledgeTypeChoice,
          }),
        }
      );

      const data = await res.json();
      if (res.ok) {
        setStatusMessage(`✅ Response submitted for Ticket #${selectedTicket.request_id}!`);
        setSelectedTicket(null);
        setHrAnswerText("");
        setSaveAsKnowledge(true);
        fetchHrRequests();
        fetchHrKnowledge();
      } else {
        alert(data.detail || "Failed to submit response.");
      }
    } catch (error) {
      console.error(error);
      alert("Could not connect to backend.");
    } finally {
      setRespondingToTicket(false);
    }
  };

  // Upload PDF Policy
  const uploadFile = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setUploading(true);
    setStatusMessage(`Uploading & indexing ${file.name}...`);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE}/upload`, {
        method: "POST",
        headers: authHeaders,
        body: formData,
      });

      const data = await res.json();
      if (res.ok) {
        setStatusMessage(`✅ ${data.message}`);
        fetchDocuments();
      } else {
        setStatusMessage(`❌ Error: ${data.detail || "Upload failed"}`);
      }
    } catch (error) {
      console.error(error);
      setStatusMessage("❌ Could not upload document.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  // Download Policy Document PDF
  const downloadDocument = async (doc) => {
    try {
      setDownloadingId(doc.document_id);
      const res = await fetch(`${API_BASE}/documents/${doc.document_id}/download`, {
        headers: authHeaders,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        alert(err.detail || "Failed to download document PDF.");
        return;
      }

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const filename = doc.document_name.toLowerCase().endsWith(".pdf")
        ? doc.document_name
        : `${doc.document_name}.pdf`;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
    } catch (err) {
      console.error("Failed to download document:", err);
      alert("Error downloading document: " + err.message);
    } finally {
      setDownloadingId(null);
    }
  };

  // Toggle Document Active / Inactive Status
  const toggleDocumentStatus = async (doc) => {
    try {
      const isCurrentlyActive = doc.status === "active";
      const url = isCurrentlyActive
        ? `${API_BASE}/documents/${doc.document_id}`
        : `${API_BASE}/documents/${doc.document_id}/activate`;
      const method = isCurrentlyActive ? "DELETE" : "POST";

      const res = await fetch(url, {
        method,
        headers: authHeaders,
      });

      const data = await res.json();
      if (res.ok) {
        setStatusMessage(`ℹ️ ${data.message}`);
        fetchDocuments();
      } else {
        alert(data.detail || "Failed to update document status.");
      }
    } catch (error) {
      console.error("Failed to update status:", error);
    }
  };

  // Toggle HR Knowledge Status
  const toggleKnowledgeStatus = async (item) => {
    try {
      const isCurrentlyApproved = item.status === "approved";
      const url = isCurrentlyApproved
        ? `${API_BASE}/hr-knowledge/${item.knowledge_id}`
        : `${API_BASE}/hr-knowledge/${item.knowledge_id}/activate`;
      const method = isCurrentlyApproved ? "DELETE" : "POST";

      const res = await fetch(url, {
        method,
        headers: authHeaders,
      });

      const data = await res.json();
      if (res.ok) {
        setStatusMessage(`ℹ️ ${data.message}`);
        fetchHrKnowledge();
      } else {
        alert(data.detail || "Failed to update knowledge status.");
      }
    } catch (error) {
      console.error("Failed to toggle knowledge status:", error);
    }
  };

  // Reset / Clear chat & Immediately return to landing screen
  const newChat = () => {
    setActiveView("chat");
    setMessages([]);
    setQuestion("");
    setTicketSuccessMsg("");

    fetch(`${API_BASE}/reset`, {
      method: "POST",
      headers: authHeaders,
    }).catch((err) => console.error("Reset error:", err));
  };

  // Quick export chat
  const exportChat = () => {
    if (messages.length === 0) {
      alert("No messages to export.");
      return;
    }
    const text = messages
      .map((m) => `[${m.timestamp}] ${m.sender === "user" ? "You" : "Chatbot"}: ${m.sender === "user" ? m.text : m.answer}`)
      .join("\n\n");
    const blob = new Blob([text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `chatbot-chat-${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Helper for user display name
  const getUserDisplayName = () => {
    if (!user || !user.username) return "Member";
    const uname = user.username.toLowerCase();
    if (uname.includes("hrteam") || user.role === "HR") return "HR Team";
    if (uname.includes("pawarutkarsh")) return "Utkarsh";
    const namePart = uname.split("@")[0].replace(/[0-9]/g, "");
    return namePart.charAt(0).toUpperCase() + namePart.slice(1);
  };

  // ------------------------------------------------------------
  // AUTHENTICATION / LOGIN SCREEN
  // ------------------------------------------------------------
  if (!token || !user) {
    return (
      <div className="auth-wrapper" data-theme={theme}>
        <div className="auth-top-controls">
          <button
            onClick={toggleTheme}
            className="top-action-btn theme-toggle-btn"
            title="Toggle theme"
          >
            {theme === "light" ? "🌙" : "☀️"}
          </button>
        </div>

        <div className="auth-card">
          <div className="auth-sphere-wrap">
            <div className="auth-sphere"></div>
          </div>

          <h1 className="auth-title">HR Policy Chatbot</h1>
          <p className="auth-subtitle">
            Grounded Policy Intelligence & Human Service Recovery
          </p>

          <form onSubmit={handleLogin} className="auth-form">
            <div className="auth-field-group">
              <label className="auth-label">Account Username or Email</label>
              <input
                type="text"
                className="auth-input"
                placeholder="e.g. pawarutkarsh1010@gmail.com"
                value={loginUsername}
                onChange={(e) => setLoginUsername(e.target.value)}
                required
              />
            </div>

            <div className="auth-field-group">
              <label className="auth-label">Password</label>
              <input
                type="password"
                className="auth-input"
                placeholder="••••••••"
                value={loginPassword}
                onChange={(e) => setLoginPassword(e.target.value)}
                required
              />
            </div>

            {loginError && (
              <div style={{ color: "#ef4444", fontSize: "13px", fontWeight: "600", marginTop: "4px" }}>
                ⚠️ {loginError}
              </div>
            )}

            <button type="submit" className="btn-auth-submit" disabled={loggingIn}>
              {loggingIn ? "Signing in..." : "Continue to Chatbot →"}
            </button>
          </form>

          <div className="quick-demo-section">
            <div className="quick-demo-heading">Quick Test Accounts</div>
            <div className="quick-demo-buttons">
              <button
                type="button"
                className="btn-demo-quick"
                onClick={() => quickLogin("pawarutkarsh1010@gmail.com", "Utkarsh@123")}
              >
                👤 Employee
                <span>Utkarsh Pawar</span>
              </button>
              <button
                type="button"
                className="btn-demo-quick"
                onClick={() => quickLogin("hrteam.ucc@gmail.com", "ucchrteam@2026")}
              >
                👔 HR Admin
                <span>HR Support Team</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Count pending tickets for badges
  const pendingTicketsCount = hrRequests.filter((r) => r.status === "Pending").length;
  const myRequestsCount = user.role === "HR" ? hrRequests.length : hrRequests.filter((r) => r.employee_username === user.username).length;

  // ------------------------------------------------------------
  // MAIN DASHBOARD INTERFACE
  // ------------------------------------------------------------
  return (
    <div className="app-canvas" data-theme={theme}>
      <div className="cortex-window">
        {/* ============================================================ */}
        {/* LEFT SIDEBAR                                                 */}
        {/* ============================================================ */}
        <aside className={`cortex-sidebar ${sidebarCollapsed ? "collapsed" : ""}`}>
          <div className="sidebar-header">
            <div className="brand-badge" onClick={newChat}>
              <div className="brand-logo-icon">✦</div>
              {!sidebarCollapsed && <span className="brand-title">Chatbot</span>}
            </div>
            <button
              className="brand-collapse-btn"
              onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
              title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            >
              {sidebarCollapsed ? "❯" : "❮"}
            </button>
          </div>

          {!sidebarCollapsed && (
            <>
              <button className="btn-new-chat" onClick={newChat}>
                <span>+</span> New chat
              </button>

              <div className="sidebar-search-wrap">
                <span className="search-icon">🔍</span>
                <input type="text" placeholder="Search" />
                <span className="search-shortcut-pill">⌘K</span>
              </div>
            </>
          )}

          <nav className="sidebar-nav">
            <button
              className={`nav-item-btn ${activeView === "chat" ? "active" : ""}`}
              onClick={() => setActiveView("chat")}
            >
              <div className="nav-item-left">
                <span className="nav-icon">🌐</span>
                {!sidebarCollapsed && <span>Explore</span>}
              </div>
            </button>

            {user.role !== "HR" && (
              <button
                className={`nav-item-btn ${activeView === "requests" ? "active" : ""}`}
                onClick={() => setActiveView("requests")}
              >
                <div className="nav-item-left">
                  <span className="nav-icon">📁</span>
                  {!sidebarCollapsed && <span>My Requests</span>}
                </div>
                {!sidebarCollapsed && myRequestsCount > 0 && (
                  <span className="nav-badge">{myRequestsCount}</span>
                )}
              </button>
            )}

            <button
              className={`nav-item-btn ${activeView === "policies" ? "active" : ""}`}
              onClick={() => setActiveView("policies")}
            >
              <div className="nav-item-left">
                <span className="nav-icon">📖</span>
                {!sidebarCollapsed && <span>Policies</span>}
              </div>
              {!sidebarCollapsed && (
                <span style={{ fontSize: "11px", color: "var(--text-tertiary)" }}>
                  {user.role === "HR" ? documents.length : documents.filter((d) => d.status === "active").length}
                </span>
              )}
            </button>

            {user.role === "HR" && (
              <>
                <button
                  className={`nav-item-btn ${activeView === "admin" ? "active" : ""}`}
                  onClick={() => setActiveView("admin")}
                >
                  <div className="nav-item-left">
                    <span className="nav-icon">📥</span>
                    {!sidebarCollapsed && <span>Employee Requests</span>}
                  </div>
                  {!sidebarCollapsed && pendingTicketsCount > 0 && (
                    <span className="nav-badge" style={{ background: "#ea580c" }}>
                      {pendingTicketsCount}
                    </span>
                  )}
                </button>

                <button
                  className={`nav-item-btn ${activeView === "knowledge" ? "active" : ""}`}
                  onClick={() => setActiveView("knowledge")}
                >
                  <div className="nav-item-left">
                    <span className="nav-icon">💡</span>
                    {!sidebarCollapsed && <span>Approved Knowledge</span>}
                  </div>
                  {!sidebarCollapsed && hrKnowledgeList.length > 0 && (
                    <span style={{ fontSize: "11px", color: "var(--text-tertiary)" }}>
                      {hrKnowledgeList.length}
                    </span>
                  )}
                </button>
              </>
            )}
          </nav>

          {!sidebarCollapsed && (
            <div className="sidebar-history-container">
              <div className="history-group-title">Today</div>
              {historyItems
                .filter((h) => h.time === "Today")
                .map((item) => (
                  <button
                    key={item.id}
                    className="history-item-btn"
                    onClick={() => handleAskQuestion(item.text)}
                    title={item.text}
                  >
                    {item.text}
                  </button>
                ))}

              <div className="history-group-title">Yesterday</div>
              {historyItems
                .filter((h) => h.time === "Yesterday")
                .map((item) => (
                  <button
                    key={item.id}
                    className="history-item-btn"
                    onClick={() => handleAskQuestion(item.text)}
                    title={item.text}
                  >
                    {item.text}
                  </button>
                ))}

              <div className="history-group-title">7 Days</div>
              {historyItems
                .filter((h) => h.time === "7 days")
                .map((item) => (
                  <button
                    key={item.id}
                    className="history-item-btn"
                    onClick={() => handleAskQuestion(item.text)}
                    title={item.text}
                  >
                    {item.text}
                  </button>
                ))}
            </div>
          )}

          <div className="sidebar-user-footer">
            <div className="user-profile-pill">
              <div className="user-avatar-circle">
                {getUserDisplayName().charAt(0)}
              </div>
              {!sidebarCollapsed && (
                <div className="user-details">
                  <span className="user-name">{user.username}</span>
                  <span className="user-role-label">
                    {user.role === "HR" ? "HR Administrator" : "Employee Member"}
                  </span>
                </div>
              )}
            </div>

            {!sidebarCollapsed && (
              <button className="logout-icon-btn" onClick={handleLogout} title="Sign Out">
                ⇥
              </button>
            )}
          </div>
        </aside>

        {/* ============================================================ */}
        {/* MAIN WORK AREA                                               */}
        {/* ============================================================ */}
        <main className="cortex-main">
          {/* Top Bar */}
          <header className="cortex-top-bar">
            <div className="model-pill-selector">
              <span className="model-dot-icon">✦</span>
              <span>HR Policy Chatbot</span>
            </div>

            <div className="top-bar-actions">
              <span className={`role-badge-pill ${user.role === "HR" ? "hr" : "employee"}`}>
                {user.role === "HR" ? "HR Admin" : "Employee"}
              </span>

              <button
                className="top-action-btn theme-toggle-btn"
                onClick={toggleTheme}
                title="Toggle Dark/Light Mode"
              >
                {theme === "light" ? "🌙" : "☀️"}
              </button>

              <button className="top-action-btn" onClick={exportChat}>
                <span>⬇</span> Export chat
              </button>
            </div>
          </header>

          {/* ------------------------------------------------------------ */}
          {/* VIEW 1: CHAT ASSISTANT                                       */}
          {/* ------------------------------------------------------------ */}
          {activeView === "chat" && (
            <div className="chat-scroll-area">
              {messages.length === 0 ? (
                /* Hero Empty State with 3D Glowing Sphere */
                <div className="chat-hero-container">
                  <div className="cortex-sphere-wrap">
                    <div className="cortex-sphere"></div>
                  </div>

                  <h3 className="hero-greeting">Hello, {getUserDisplayName()}</h3>
                  <h1 className="hero-headline">How can I assist you today?</h1>

                  {/* Main Prompt Box */}
                  <div className="prompt-box-container">
                    <textarea
                      className="prompt-textarea"
                      placeholder="Ask me anything..."
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && !e.shiftKey) {
                          e.preventDefault();
                          handleAskQuestion();
                        }
                      }}
                    />

                    <div className="prompt-box-footer">
                      <div className="prompt-features-left">
                        <span className="feature-pill-badge">
                          <span>✨</span> Hybrid RAG
                        </span>
                        <span className="feature-pill-badge" style={{ background: "transparent" }}>
                          <span>📚</span> Policy Documents
                        </span>
                      </div>

                      <div className="prompt-actions-right">
                        <button className="tool-icon-btn" title="AI Parameters">⚙️</button>
                        <button className="tool-icon-btn" title="Web/Cloud Connected">🌐</button>
                        <button
                          className="btn-send-message"
                          onClick={() => handleAskQuestion()}
                          disabled={loading || !question.trim()}
                          title="Send message"
                        >
                          ↑
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Suggestion Cards Grid */}
                  <div className="hero-suggestions-grid">
                    <div
                      className="suggestion-card"
                      onClick={() => handleAskQuestion("Can i bring my family to office?")}
                    >
                      <div className="suggestion-icon">👨‍👩‍👧</div>
                      <div className="suggestion-title">Family & Guests</div>
                      <div className="suggestion-desc">
                        Check office visit guidelines and personalized approvals.
                      </div>
                    </div>

                    <div
                      className="suggestion-card"
                      onClick={() => handleAskQuestion("What is the telecommuting and flexible work policy?")}
                    >
                      <div className="suggestion-icon">⏱</div>
                      <div className="suggestion-title">Flexible Work</div>
                      <div className="suggestion-desc">
                        Review core hours, WFH eligibility, and consent requirements.
                      </div>
                    </div>

                    <div
                      className="suggestion-card"
                      onClick={() => handleAskQuestion("How do I claim internet expense reimbursements?")}
                    >
                      <div className="suggestion-icon">💡</div>
                      <div className="suggestion-title">Reimbursements</div>
                      <div className="suggestion-desc">
                        Find internet, gym subsidy, and expense claim limits.
                      </div>
                    </div>
                  </div>

                  <div className="hero-footer-note">
                    Powered by Hybrid Semantic Retrieval & Grounded Policy Intelligence.{" "}
                    <a href="#requests" onClick={() => setActiveView(user.role === "HR" ? "admin" : "requests")}>
                      {user.role === "HR" ? "View Employee Requests" : "View your HR Tickets"}
                    </a>
                  </div>
                </div>
              ) : (
                /* Active Conversation Stream */
                <div className="conversation-wrap">
                  {messages.map((msg, idx) => (
                    <div key={idx} className={`message-card ${msg.sender}`}>
                      <div className={`message-avatar ${msg.sender === "user" ? "user-av" : "bot-av"}`}>
                        {msg.sender === "user" ? getUserDisplayName().charAt(0) : "✦"}
                      </div>

                      <div className="message-bubble">
                        {msg.sender === "bot" && (
                          <div className="answer-header-meta">
                            <span className={`status-badge ${msg.status === "answered" ? "answered" : "insufficient"}`}>
                              {msg.status === "answered" ? "✓ Grounded Policy Answer" : "⚠️ Policy Verification Needed"}
                            </span>

                            {msg.confidence !== undefined && (
                              <span className="confidence-pill">
                                {Math.round(msg.confidence * 100)}% Confidence
                              </span>
                            )}
                          </div>
                        )}

                        <div className="answer-text-content">{msg.text || msg.answer}</div>

                        {/* Citations */}
                        {msg.sources && msg.sources.length > 0 && (
                          <div className="answer-sources-container">
                            <div className="sources-heading">Verified Sources & Evidence</div>
                            <div className="source-chips-list">
                              {msg.sources.map((src, sIdx) => (
                                <span key={sIdx} className="source-chip">
                                  {src.type === "policy"
                                    ? `📄 ${src.document_name} (Page ${src.page})`
                                    : `🔒 ${src.title || "HR Response"} • ${src.question || ""}`}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Escalation to HR if Insufficient Context */}
                        {msg.status === "insufficient_context" && (
                          <div className="escalate-hr-box">
                            <div className="escalate-title">Need Official Confirmation?</div>
                            <div className="escalate-desc">
                              This matter requires HR confirmation or an individual exception. Would you like to escalate this directly to the HR team?
                            </div>
                            <button
                              className="btn-ask-hr-submit"
                              onClick={() => handleAskHR(msg)}
                              disabled={submittingTicket}
                            >
                              {submittingTicket ? "Submitting..." : "🚀 Ask HR (Create Support Ticket)"}
                            </button>

                            {ticketSuccessMsg && (
                              <div className="ticket-alert-success">{ticketSuccessMsg}</div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}

                  {loading && (
                    <div className="message-card bot">
                      <div className="message-avatar bot-av">✦</div>
                      <div className="message-bubble" style={{ color: "var(--text-secondary)" }}>
                        <span>Searching policy documents and generating grounded answer...</span>
                      </div>
                    </div>
                  )}

                  <div ref={chatEndRef} />
                </div>
              )}
            </div>
          )}

          {/* Conversation Input pinned at bottom if conversation is active */}
          {activeView === "chat" && messages.length > 0 && (
            <div className="conversation-input-bar">
              <div className="prompt-box-container" style={{ margin: "0 auto" }}>
                <textarea
                  className="prompt-textarea"
                  style={{ minHeight: "44px" }}
                  placeholder="Ask a follow-up policy question..."
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      handleAskQuestion();
                    }
                  }}
                />

                <div className="prompt-box-footer">
                  <div className="prompt-features-left">
                    <span className="feature-pill-badge">✨ Hybrid RAG</span>
                  </div>

                  <div className="prompt-actions-right">
                    <button
                      className="btn-send-message"
                      onClick={() => handleAskQuestion()}
                      disabled={loading || !question.trim()}
                    >
                      ↑
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* VIEW 2: MY HR REQUESTS / TICKETS                             */}
          {/* ------------------------------------------------------------ */}
          {activeView === "requests" && (
            <div className="view-content-container">
              <div className="view-header">
                <h1 className="view-title">My HR Requests & Tickets</h1>
                <p className="view-subtitle">
                  Track questions escalated to the HR team and view official responses.
                </p>
              </div>

              <div className="tickets-list">
                {(user.role === "HR"
                  ? hrRequests
                  : hrRequests.filter((r) => r.employee_username === user.username)
                ).length === 0 ? (
                  <div style={{ padding: "40px 0", textAlign: "center", color: "var(--text-tertiary)" }}>
                    No support tickets submitted yet.
                  </div>
                ) : (
                  (user.role === "HR"
                    ? hrRequests
                    : hrRequests.filter((r) => r.employee_username === user.username)
                  ).map((t) => (
                    <div key={t.request_id} className="ticket-item-card">
                      <div className="ticket-card-top">
                        <span className="ticket-id-badge">{t.request_id}</span>
                        <span
                          className={`ticket-status-pill ${
                            t.status === "Resolved" ? "resolved" : "pending"
                          }`}
                        >
                          {t.status}
                        </span>
                      </div>

                      <div className="ticket-question-text">Q: {t.question}</div>
                      <div style={{ fontSize: "12px", color: "var(--text-tertiary)", marginBottom: "8px" }}>
                        Submitted on: {new Date(t.created_at).toLocaleString()}
                        {user.role === "HR" && ` • By: ${t.employee_username}`}
                      </div>

                      {t.hr_response && (
                        <div className="hr-response-box">
                          <div className="hr-response-header">Official HR Response</div>
                          <div className="hr-response-body">{t.hr_response}</div>
                          {t.resolved_at && (
                            <div style={{ fontSize: "11px", color: "var(--text-tertiary)", marginTop: "6px" }}>
                              Resolved on: {new Date(t.resolved_at).toLocaleString()}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ))
                )}
              </div>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* VIEW 3: POLICIES LIBRARY                                     */}
          {/* ------------------------------------------------------------ */}
          {activeView === "policies" && (
            <div className="view-content-container">
              <div className="view-header">
                <h1 className="view-title">Policy Documents Library</h1>
                <p className="view-subtitle">
                  Active company guidelines and handbook documents indexed for AI policy grounding.
                </p>
              </div>

              {/* Policy Upload Section (HR Only) */}
              {user.role === "HR" && (
                <div
                  className="upload-dropzone"
                  onClick={() => document.getElementById("pdf-file-input").click()}
                  style={{ marginBottom: "20px" }}
                >
                  <input
                    type="file"
                    id="pdf-file-input"
                    accept=".pdf"
                    style={{ display: "none" }}
                    onChange={uploadFile}
                  />
                  <div style={{ fontSize: "28px", marginBottom: "8px" }}>📤</div>
                  <div style={{ fontWeight: 700, fontSize: "14px", color: "var(--text-primary)" }}>
                    {uploading ? "Indexing Document..." : "Click or Drag & Drop PDF Policy Document"}
                  </div>
                  <div style={{ fontSize: "12px", color: "var(--text-tertiary)", marginTop: "4px" }}>
                    PDF will be split into dense embeddings + BM25 keyword index automatically.
                  </div>
                </div>
              )}

              {statusMessage && (
                <div style={{ padding: "12px", background: "var(--card-bg)", border: "1px solid var(--accent-purple)", borderRadius: "10px", marginBottom: "20px", fontSize: "13px", fontWeight: "600" }}>
                  {statusMessage}
                </div>
              )}

              {(() => {
                const displayedDocuments = user.role === "HR"
                  ? documents
                  : documents.filter((d) => d.status === "active");

                if (displayedDocuments.length === 0) {
                  return (
                    <div style={{ padding: "40px 0", textAlign: "center", color: "var(--text-tertiary)" }}>
                      {user.role === "HR"
                        ? "No policy documents registered yet."
                        : "No active policy documents currently available."}
                    </div>
                  );
                }

                return (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Document Name</th>
                        <th>Version</th>
                        <th>Chunks</th>
                        {user.role === "HR" && <th>Status</th>}
                        <th>Uploaded</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {displayedDocuments.map((d) => (
                        <tr key={d.document_id}>
                          <td style={{ fontWeight: 600 }}>📄 {d.document_name}</td>
                          <td>v{d.version}</td>
                          <td>{d.number_of_chunks}</td>
                          {user.role === "HR" && (
                            <td>
                              <span
                                className="status-badge"
                                style={{
                                  background: d.status === "active" ? "var(--success-bg)" : "var(--card-bg)",
                                  color: d.status === "active" ? "var(--success-text)" : "var(--text-tertiary)",
                                }}
                              >
                                {d.status}
                              </span>
                            </td>
                          )}
                          <td style={{ color: "var(--text-tertiary)" }}>
                            {new Date(d.uploaded_at).toLocaleDateString()}
                          </td>
                          <td>
                            <div style={{ display: "flex", gap: "8px", alignItems: "center", flexWrap: "wrap" }}>
                              <button
                                className="btn-download-doc"
                                onClick={() => downloadDocument(d)}
                                disabled={downloadingId === d.document_id}
                                title={`Download ${d.document_name}`}
                              >
                                {downloadingId === d.document_id ? "⏳ Downloading..." : "⬇ Download PDF"}
                              </button>

                              {user.role === "HR" && (
                                d.status === "active" ? (
                                  <button
                                    className="btn-toggle-deactivate"
                                    onClick={() => toggleDocumentStatus(d)}
                                  >
                                    Deactivate ✕
                                  </button>
                                ) : (
                                  <button
                                    className="btn-toggle-activate"
                                    onClick={() => toggleDocumentStatus(d)}
                                  >
                                    Activate ✓
                                  </button>
                                )
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                );
              })()}
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* VIEW 4: EMPLOYEE REQUESTS QUEUE (HR ONLY)                    */}
          {/* ------------------------------------------------------------ */}
          {activeView === "admin" && user.role === "HR" && (
            <div className="view-content-container">
              <div className="view-header">
                <h1 className="view-title">Employee Requests Queue</h1>
                <p className="view-subtitle">
                  Review incoming employee inquiries, investigate context, and submit official responses.
                </p>
              </div>

              {/* Metrics Row (3 cards: Total, Pending, Resolved) */}
              <div className="metrics-row">
                <div className="metric-card">
                  <div className="metric-num">{hrRequests.length}</div>
                  <div className="metric-label">Total Tickets</div>
                </div>
                <div className="metric-card">
                  <div className="metric-num" style={{ color: "#ea580c" }}>
                    {pendingTicketsCount}
                  </div>
                  <div className="metric-label">Pending Queue</div>
                </div>
                <div className="metric-card">
                  <div className="metric-num" style={{ color: "#10b981" }}>
                    {hrRequests.filter((r) => r.status === "Resolved").length}
                  </div>
                  <div className="metric-label">Resolved Tickets</div>
                </div>
              </div>

              {statusMessage && (
                <div style={{ padding: "12px", background: "var(--card-bg)", border: "1px solid var(--accent-purple)", borderRadius: "10px", marginBottom: "20px", fontSize: "13px", fontWeight: "600" }}>
                  {statusMessage}
                </div>
              )}

              {/* Tickets Pending Review */}
              <h2 style={{ fontSize: "18px", fontWeight: 700, marginBottom: "14px" }}>
                Employee Requests
              </h2>

              <div className="tickets-list" style={{ marginBottom: "32px" }}>
                {hrRequests.map((t) => (
                  <div key={t.request_id} className="ticket-item-card">
                    <div className="ticket-card-top">
                      <div>
                        <span className="ticket-id-badge">{t.request_id}</span>
                        <span style={{ fontSize: "12px", color: "var(--text-tertiary)", marginLeft: "10px" }}>
                          From: {t.employee_username}
                        </span>
                      </div>
                      <span className={`ticket-status-pill ${t.status === "Resolved" ? "resolved" : "pending"}`}>
                        {t.status}
                      </span>
                    </div>

                    <div className="ticket-question-text">{t.question}</div>

                    {t.hr_response ? (
                      <div className="hr-response-box">
                        <div className="hr-response-header">Your Submitted Response</div>
                        <div className="hr-response-body">{t.hr_response}</div>
                      </div>
                    ) : (
                      <button
                        className="top-action-btn"
                        style={{ background: "var(--accent-purple)", color: "white", marginTop: "10px" }}
                        onClick={() => {
                          setSelectedTicket(t);
                          setHrAnswerText("");
                        }}
                      >
                        ✍️ Respond to Ticket
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ------------------------------------------------------------ */}
          {/* VIEW 5: APPROVED KNOWLEDGE BASE (HR ONLY)                    */}
          {/* ------------------------------------------------------------ */}
          {activeView === "knowledge" && user.role === "HR" && (
            <div className="view-content-container">
              <div className="view-header">
                <h1 className="view-title">Approved Knowledge Base</h1>
                <p className="view-subtitle">
                  Review and manage reusable official HR answers and policy guidance.
                </p>
              </div>

              {statusMessage && (
                <div style={{ padding: "12px", background: "var(--card-bg)", border: "1px solid var(--accent-purple)", borderRadius: "10px", marginBottom: "20px", fontSize: "13px", fontWeight: "600" }}>
                  {statusMessage}
                </div>
              )}

              {hrKnowledgeList.length === 0 ? (
                <div style={{ padding: "40px 0", textAlign: "center", color: "var(--text-tertiary)", border: "1px solid var(--card-border)", borderRadius: "12px" }}>
                  No knowledge base entries recorded yet.
                </div>
              ) : (
                <table className="data-table" style={{ marginBottom: "32px" }}>
                  <thead>
                    <tr>
                      <th>Question</th>
                      <th>Scope / Type</th>
                      <th>Status</th>
                      <th>Created By</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hrKnowledgeList.map((item) => (
                      <tr key={item.knowledge_id}>
                        <td style={{ fontWeight: 600, maxWidth: "340px" }} title={item.answer}>
                          {item.question}
                        </td>
                        <td>
                          <span
                            className="status-badge"
                            style={{
                              background: item.knowledge_type === "employee_specific" ? "rgba(234, 88, 12, 0.12)" : "rgba(99, 102, 241, 0.12)",
                              color: item.knowledge_type === "employee_specific" ? "#ea580c" : "var(--accent-purple)",
                            }}
                          >
                            {item.knowledge_type === "employee_specific"
                              ? "Employee Specific"
                              : item.knowledge_type === "general_hr_information"
                              ? "Company FAQ"
                              : "General Policy"}
                          </span>
                        </td>
                        <td>
                          <span
                            className="status-badge"
                            style={{
                              background: item.status === "approved" ? "var(--success-bg)" : "rgba(239, 68, 68, 0.12)",
                              color: item.status === "approved" ? "var(--success-text)" : "#dc2626",
                            }}
                          >
                            {item.status}
                          </span>
                        </td>
                        <td style={{ color: "var(--text-tertiary)" }}>
                          {item.created_by_username || "HR"}
                        </td>
                        <td>
                          {item.status === "approved" ? (
                            <button
                              className="btn-toggle-deactivate"
                              onClick={() => toggleKnowledgeStatus(item)}
                            >
                              Deactivate ✕
                            </button>
                          ) : (
                            <button
                              className="btn-toggle-activate"
                              onClick={() => toggleKnowledgeStatus(item)}
                            >
                              Activate ✓
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}

          {/* ============================================================ */}
          {/* HR RESPONSE MODAL                                            */}
          {/* ============================================================ */}
          {selectedTicket && (
            <div className="modal-overlay">
              <div className="modal-card">
                <h3 style={{ fontSize: "18px", fontWeight: 800, marginBottom: "8px" }}>
                  Respond to Ticket #{selectedTicket.request_id}
                </h3>
                <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginBottom: "16px" }}>
                  Employee: <strong>{selectedTicket.employee_username}</strong>
                </p>

                <div style={{ padding: "12px", background: "var(--card-bg)", borderRadius: "10px", marginBottom: "16px", fontStyle: "italic", fontSize: "13.5px" }}>
                  "{selectedTicket.question}"
                </div>

                <form onSubmit={submitHRResponse}>
                  <div style={{ marginBottom: "14px" }}>
                    <label style={{ display: "block", fontSize: "12px", fontWeight: 700, marginBottom: "6px" }}>
                      HR Official Response
                    </label>
                    <textarea
                      style={{
                        width: "100%",
                        minHeight: "80px",
                        background: "var(--input-bg)",
                        border: "1px solid var(--input-border)",
                        borderRadius: "10px",
                        padding: "10px",
                        fontSize: "13.5px",
                        color: "var(--text-primary)",
                        boxSizing: "border-box",
                        fontFamily: "inherit",
                      }}
                      placeholder="Type the official answer..."
                      value={hrAnswerText}
                      onChange={(e) => setHrAnswerText(e.target.value)}
                      required
                    />
                  </div>

                  <div style={{ marginBottom: "14px" }}>
                    <label style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "13px", cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={saveAsKnowledge}
                        onChange={(e) => setSaveAsKnowledge(e.target.checked)}
                      />
                      <span>💾 Save as reusable HR Knowledge</span>
                    </label>
                  </div>

                  {saveAsKnowledge && (
                    <div style={{ marginBottom: "16px" }}>
                      <label style={{ display: "block", fontSize: "12px", fontWeight: 700, marginBottom: "6px" }}>
                        Knowledge Category
                      </label>
                      <select
                        style={{
                          width: "100%",
                          height: "38px",
                          background: "var(--input-bg)",
                          border: "1px solid var(--input-border)",
                          borderRadius: "10px",
                          padding: "0 10px",
                          color: "var(--text-primary)",
                        }}
                        value={knowledgeTypeChoice}
                        onChange={(e) => setKnowledgeTypeChoice(e.target.value)}
                      >
                        <option value="general_policy">General Policy (Shared Globally with All Employees)</option>
                        <option value="general_hr_information">General HR Information (Company FAQ)</option>
                        <option value="employee_specific">Employee Specific (Personalized to this employee only)</option>
                      </select>
                    </div>
                  )}

                  <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px" }}>
                    <button
                      type="button"
                      className="top-action-btn"
                      onClick={() => setSelectedTicket(null)}
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      className="btn-auth-submit"
                      style={{ width: "auto", padding: "0 20px", marginTop: 0 }}
                      disabled={respondingToTicket}
                    >
                      {respondingToTicket ? "Submitting..." : "Submit Response ✅"}
                    </button>
                  </div>
                </form>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;