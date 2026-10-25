import { useState, useEffect } from "react";
import "./App.css";
import uccLogo from "./assets/ucc-logo.jpg";

const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  "https://mini-rag-chatbot-production-571b.up.railway.app";

function App() {
  const [token, setToken] = useState(localStorage.getItem("token") || "");
  const [user, setUser] = useState(
    JSON.parse(localStorage.getItem("user") || "null")
  );

  // Login form state
  const [loginUsername, setLoginUsername] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginError, setLoginError] = useState("");
  const [loggingIn, setLoggingIn] = useState(false);

  // Main app state
  const [documents, setDocuments] = useState([]);
  const [hrRequests, setHrRequests] = useState([]);
  const [question, setQuestion] = useState("");
  const [responseObj, setResponseObj] = useState(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");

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

  // HR Knowledge base state
  const [hrKnowledgeList, setHrKnowledgeList] = useState([]);

  const authHeaders = {
    Authorization: `Bearer ${token}`,
  };

  const handleLogout = () => {
    setToken("");
    setUser(null);
    localStorage.removeItem("token");
    localStorage.removeItem("user");
    setQuestion("");
    setResponseObj(null);
    setStatusMessage("");
    setDocuments([]);
    setHrRequests([]);
    setHrKnowledgeList([]);
    setSelectedTicket(null);
  };

  const handleLogin = async (e) => {
    if (e) e.preventDefault();
    if (!loginUsername.trim() || !loginPassword.trim()) {
      setLoginError("Please enter both username and password.");
      return;
    }

    setLoggingIn(true);
    setLoginError("");

    try {
      const res = await fetch(`${API_BASE}/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: loginUsername.trim(),
          password: loginPassword,
        }),
      });

      const data = await res.json();
      if (res.ok) {
        setToken(data.access_token);
        setUser(data.user);
        localStorage.setItem("token", data.access_token);
        localStorage.setItem("user", JSON.stringify(data.user));
        setLoginUsername("");
        setLoginPassword("");
      } else {
        setLoginError(data.detail || "Invalid credentials.");
      }
    } catch (error) {
      console.error("Login error:", error);
      setLoginError("Could not connect to backend.");
    } finally {
      setLoggingIn(false);
    }
  };

  const quickLogin = (username, password) => {
    setLoginUsername(username);
    setLoginPassword(password);
  };

  const fetchDocuments = async () => {
    if (!token || user?.role !== "HR") return;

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
      }
    } catch (error) {
      console.error("Failed to toggle knowledge status:", error);
    }
  };

  useEffect(() => {
    if (token) {
      if (user?.role === "HR") {
        fetchDocuments();
        fetchHrKnowledge();
      }
      fetchHrRequests();
    }
  }, [token, user]);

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
      }
    } catch (error) {
      console.error("Failed to update status:", error);
    }
  };

  const askQuestion = async () => {
    if (!question.trim()) return;

    setLoading(true);
    setTicketSuccessMsg("");
    setResponseObj({
      status: "loading",
      answer: "Searching policy context and generating grounded answer...",
    });

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders,
        },
        body: JSON.stringify({
          question: question,
        }),
      });

      if (res.status === 401) {
        handleLogout();
        return;
      }

      const data = await res.json();
      setResponseObj(data);
    } catch (error) {
      console.error(error);
      setResponseObj({
        status: "service_unavailable",
        answer: "Could not connect to the backend service.",
      });
    } finally {
      setLoading(false);
    }
  };

  const handleAskHR = async () => {
    if (!responseObj) return;

    setSubmittingTicket(true);
    try {
      const res = await fetch(`${API_BASE}/hr-requests`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders,
        },
        body: JSON.stringify({
          question: question,
          search_query: responseObj.search_query || question,
          retrieved_context: responseObj.retrieved_context || "",
          sources: responseObj.sources || [],
        }),
      });

      const data = await res.json();
      if (res.ok) {
        setTicketSuccessMsg(
          `✅ Ticket #${data.request.request_id} has been submitted to HR. You can track its status in 'My HR Requests' below.`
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
        const knowMsg = data.knowledge
          ? " and added to Reusable HR Knowledge Base!"
          : "!";
        setStatusMessage(
          `✅ Response submitted for Ticket #${selectedTicket.request_id}${knowMsg}`
        );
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

  const newChat = async () => {
    try {
      await fetch(`${API_BASE}/reset`, {
        method: "POST",
        headers: authHeaders,
      });
      setStatusMessage("Conversation memory cleared.");
    } catch (error) {
      console.error(error);
    }

    setQuestion("");
    setResponseObj(null);
    setTicketSuccessMsg("");
  };

  // LOGIN SCREEN — UCC ENVIRONMENTAL BRANDING
  if (!token || !user) {
    return (
      <div className="ucc-login-wrapper">
        <div className="ucc-top-utility-bar">
          <div className="utility-left">
            <span className="utility-tag">UCC Environmental</span>
            <span className="utility-divider">•</span>
            <span>Heavy Industrial Air, Water & Solids Solutions</span>
          </div>
          <div className="utility-right">
            <span>Official HR Operations Portal</span>
          </div>
        </div>

        <div className="ucc-login-center">
          <div className="ucc-login-card">
            <div className="ucc-login-logo-container">
              <img src={uccLogo} alt="UCC Environmental" className="ucc-login-logo" />
              <h1 className="ucc-login-title">HR Policy & Intelligence Portal</h1>
              <p className="ucc-login-subtitle">Sign in to access official company policy intelligence & HR support</p>
            </div>

            <form onSubmit={handleLogin} className="ucc-login-form">
              <div className="form-field">
                <label>Corporate Email / Username</label>
                <input
                  type="text"
                  placeholder="e.g., employee@example.com"
                  value={loginUsername}
                  onChange={(e) => setLoginUsername(e.target.value)}
                  required
                />
              </div>

              <div className="form-field">
                <label>Password</label>
                <input
                  type="password"
                  placeholder="Enter your corporate password"
                  value={loginPassword}
                  onChange={(e) => setLoginPassword(e.target.value)}
                  required
                />
              </div>

              {loginError && <div className="error-alert">{loginError}</div>}

              <button type="submit" className="btn-ucc-submit" disabled={loggingIn}>
                {loggingIn ? "Authenticating..." : "Sign In to UCC Portal"}
              </button>
            </form>

            <div className="ucc-quick-login-box">
              <p className="quick-login-tag">💡 Quick Login (Dev / Test Accounts):</p>
              <div className="quick-btn-group">
                <button
                  type="button"
                  className="btn-quick-role"
                  onClick={() => quickLogin("employee@example.com", "employee123")}
                >
                  👤 Employee Account
                </button>
                <button
                  type="button"
                  className="btn-quick-role"
                  onClick={() => quickLogin("hr@example.com", "hr123")}
                >
                  🛡️ HR Admin Account
                </button>
              </div>
            </div>
          </div>
        </div>

        <footer className="ucc-corporate-footer">
          <div className="footer-inner">
            <div className="footer-copy">
              <span>© {new Date().getFullYear()} UCC Environmental. All rights reserved.</span>
            </div>
            <div className="footer-confidential">
              <span>Confidential • Internal Human Resources Portal</span>
            </div>
          </div>
        </footer>
      </div>
    );
  }

  // AUTHENTICATED APP SCREEN
  const isHR = user.role === "HR";
  const activeCount = documents.filter((d) => d.status === "active").length;
  const pendingCount = hrRequests.filter((r) => r.status === "Pending").length;
  const approvedKnowledgeCount = hrKnowledgeList.filter((k) => k.status === "approved").length;

  return (
    <div className="ucc-app-wrapper">
      {/* 1. TOP UTILITY BAR */}
      <div className="ucc-top-utility-bar">
        <div className="utility-left">
          <span className="utility-tag">UCC Environmental</span>
          <span className="utility-divider">•</span>
          <span>Global Air, Water & Solids Environmental Technologies</span>
        </div>
        <div className="utility-right">
          <span>📍 Global Operations / India</span>
          <span className="utility-divider">•</span>
          <span>Security Clearance: {user.role}</span>
        </div>
      </div>

      {/* 2. MAIN CORPORATE HEADER */}
      <header className="ucc-main-header">
        <div className="ucc-nav-container">
          <div className="brand-wrapper">
            <img src={uccLogo} alt="UCC Environmental" className="ucc-header-logo" />
            <div className="brand-divider"></div>
            <div className="brand-titles">
              <span className="brand-portal-title">HR Policy & Intelligence Portal</span>
              <span className="brand-portal-sub">{isHR ? "HR Administrator Operations" : "Employee Knowledge & Services"}</span>
            </div>
          </div>

          <div className="user-nav-actions">
            <div className="user-pill">
              <div className="user-avatar">{user.username.charAt(0).toUpperCase()}</div>
              <span className="user-email-text">{user.username}</span>
              <span className={`role-badge role-${user.role.toLowerCase()}`}>
                {user.role === "HR" ? "🛡️ HR Admin" : "👤 Employee"}
              </span>
            </div>
            <button className="btn-ucc-logout" onClick={handleLogout} title="Log out of session">
              Logout 🚪
            </button>
          </div>
        </div>
      </header>

      {/* 3. HERO / STATS BANNER */}
      <section className="ucc-hero-banner">
        <div className="hero-inner">
          <div className="hero-badge-row">
            <span className="hero-pill">Official Enterprise Policy Knowledge Base</span>
          </div>
          <h1>
            {isHR
              ? "HR Operations & Policy Governance Dashboard"
              : "Enterprise HR Policy & Employee Support Assistant"}
          </h1>
          <p className="hero-subtitle">
            {isHR
              ? "Manage official UCC policy documents, review and resolve employee escalation tickets, and curate reusable knowledge for automated company-wide guidance."
              : "Search verified company policies, leave entitlements, telecommuting guidelines, and expense reimbursement protocols with instant grounded citations."}
          </p>

          <div className="hero-stats-row">
            {isHR ? (
              <>
                <div className="stat-chip">
                  <span>Active Policies:</span>
                  <strong>{activeCount} / {documents.length}</strong>
                </div>
                <div className="stat-chip">
                  <span>Pending Requests:</span>
                  <strong>{pendingCount}</strong>
                </div>
                <div className="stat-chip">
                  <span>Reusable Knowledge:</span>
                  <strong>{approvedKnowledgeCount} Items</strong>
                </div>
              </>
            ) : (
              <>
                <div className="stat-chip">
                  <span>My Active Requests:</span>
                  <strong>{hrRequests.length} Submitted</strong>
                </div>
                <div className="stat-chip">
                  <span>Policy RAG Status:</span>
                  <strong>Online & Grounded</strong>
                </div>
                <div className="stat-chip">
                  <span>Retrieval Engine:</span>
                  <strong>Sub-3s Optimized</strong>
                </div>
              </>
            )}
          </div>
        </div>
      </section>

      {/* 4. MAIN WORKSPACE CONTENT */}
      <main className="ucc-main-content">

      {/* HR-ONLY: DOCUMENT MANAGEMENT SECTION */}
      {isHR && (
        <section className="ucc-card doc-section">
          <div className="ucc-card-header">
            <h2>
              📚 Document Management ({activeCount} active / {documents.length} total)
            </h2>
          </div>

          <div className="upload-row">
            <label className={`upload-btn ${uploading ? "disabled" : ""}`}>
              {uploading ? "Processing PDF..." : "➕ Upload New Policy PDF"}
              <input
                type="file"
                accept=".pdf"
                onChange={uploadFile}
                disabled={uploading}
                style={{ display: "none" }}
              />
            </label>
          </div>

          {statusMessage && <div className="status-banner">{statusMessage}</div>}

          {documents.length === 0 ? (
            <p className="empty-state">
              No documents uploaded yet. Upload your first HR policy PDF above.
            </p>
          ) : (
            <div className="doc-table-wrapper">
              <table className="doc-table">
                <thead>
                  <tr>
                    <th>Document Name</th>
                    <th>Version</th>
                    <th>Chunks</th>
                    <th>Uploaded</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {documents.map((doc) => (
                    <tr
                      key={doc.document_id}
                      className={doc.status === "inactive" ? "row-inactive" : ""}
                    >
                      <td className="doc-name" title={doc.document_name}>
                        📄 {doc.document_name}
                      </td>
                      <td>v{doc.version}</td>
                      <td>{doc.number_of_chunks}</td>
                      <td>{new Date(doc.uploaded_at).toLocaleDateString()}</td>
                      <td>
                        <span className={`badge ${doc.status}`}>
                          {doc.status}
                        </span>
                      </td>
                      <td>
                        <button
                          className={`btn-action ${
                            doc.status === "active"
                              ? "btn-deactivate"
                              : "btn-activate"
                          }`}
                          onClick={() => toggleDocumentStatus(doc)}
                        >
                          {doc.status === "active" ? "Deactivate" : "Activate"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* HR-ONLY: EMPLOYEE REQUEST QUEUE */}
      {isHR && (
        <section className="ucc-card hr-queue-section">
          <div className="ucc-card-header">
            <h2>
              📥 Employee HR Requests Queue ({pendingCount} pending / {hrRequests.length} total)
            </h2>
          </div>

          {hrRequests.length === 0 ? (
            <p className="empty-state">
              No employee requests in the queue right now.
            </p>
          ) : (
            <div className="doc-table-wrapper">
              <table className="doc-table">
                <thead>
                  <tr>
                    <th>Ticket ID</th>
                    <th>Employee</th>
                    <th>Question</th>
                    <th>Date</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {hrRequests.map((req) => (
                    <tr key={req.request_id}>
                      <td>
                        <strong>{req.request_id}</strong>
                      </td>
                      <td>{req.employee_username}</td>
                      <td className="doc-name" title={req.question}>
                        {req.question}
                      </td>
                      <td>{new Date(req.created_at).toLocaleDateString()}</td>
                      <td>
                        <span className={`badge-status status-${req.status.toLowerCase().replace(" ", "-")}`}>
                          {req.status}
                        </span>
                      </td>
                      <td>
                        <button
                          className="btn-action btn-review"
                          onClick={() => {
                            setSelectedTicket(req);
                            setHrAnswerText(req.hr_response || "");
                            setHrStatusChoice(req.status === "Pending" ? "Resolved" : req.status);
                          }}
                        >
                          {req.status === "Resolved" ? "View / Edit" : "Respond 💬"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* HR RESPOND PANEL */}
          {selectedTicket && (
            <div className="ticket-modal-card">
              <div className="modal-header">
                <h3>✍️ Review & Respond to Ticket #{selectedTicket.request_id}</h3>
                <button
                  className="btn-close"
                  onClick={() => setSelectedTicket(null)}
                >
                  ✕
                </button>
              </div>

              <div className="ticket-detail-grid">
                <div>
                  <strong>Employee:</strong> {selectedTicket.employee_username}
                </div>
                <div>
                  <strong>Status:</strong> {selectedTicket.status}
                </div>
                <div className="full-col">
                  <strong>Employee Question:</strong>
                  <p className="question-highlight">"{selectedTicket.question}"</p>
                </div>
                {selectedTicket.search_query && (
                  <div className="full-col">
                    <strong>Search Query:</strong> <em>"{selectedTicket.search_query}"</em>
                  </div>
                )}
                {selectedTicket.retrieved_context && (
                  <div className="full-col">
                    <strong>RAG Retrieved Context:</strong>
                    <pre className="context-snippet">{selectedTicket.retrieved_context}</pre>
                  </div>
                )}
              </div>

              <form onSubmit={submitHRResponse} className="hr-response-form">
                <label>
                  <strong>HR Response:</strong>
                </label>
                <textarea
                  rows="4"
                  placeholder="Type the official HR response here..."
                  value={hrAnswerText}
                  onChange={(e) => setHrAnswerText(e.target.value)}
                  required
                />

                <div className="knowledge-checkbox-row">
                  <label className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={saveAsKnowledge}
                      onChange={(e) => setSaveAsKnowledge(e.target.checked)}
                    />
                    <span>💾 <strong>Save as reusable HR Knowledge</strong> (Indexed for future automated employee Q&A)</span>
                  </label>
                </div>

                {saveAsKnowledge && (
                  <div className="knowledge-type-row">
                    <label>Knowledge Category:</label>
                    <select
                      value={knowledgeTypeChoice}
                      onChange={(e) => setKnowledgeTypeChoice(e.target.value)}
                    >
                      <option value="general_policy">General Policy</option>
                      <option value="general_hr_information">General HR Information</option>
                      <option value="employee_specific">Employee Specific (Not Shared Globally)</option>
                    </select>
                  </div>
                )}

                <div className="form-actions">
                  <div className="status-select-wrap">
                    <label>Set Ticket Status:</label>
                    <select
                      value={hrStatusChoice}
                      onChange={(e) => setHrStatusChoice(e.target.value)}
                    >
                      <option value="Resolved">Resolved (Complete)</option>
                      <option value="In Progress">In Progress</option>
                      <option value="Pending">Pending</option>
                    </select>
                  </div>

                  <button
                    type="submit"
                    className="btn-ucc-primary"
                    disabled={respondingToTicket}
                  >
                    {respondingToTicket ? "Saving..." : "Submit Response ✅"}
                  </button>
                </div>
              </form>
            </div>
          )}
        </section>
      )}

      {/* HR-ONLY: REUSABLE KNOWLEDGE BASE SECTION */}
      {isHR && (
        <section className="ucc-card hr-knowledge-section">
          <div className="ucc-card-header">
            <h2>
              📖 Reusable HR Knowledge Base ({hrKnowledgeList.filter((k) => k.status === "approved").length} approved / {hrKnowledgeList.length} total)
            </h2>
          </div>

          {hrKnowledgeList.length === 0 ? (
            <p className="empty-state">
              No knowledge entries saved yet. When resolving employee HR requests, check "Save as reusable HR Knowledge" to index them.
            </p>
          ) : (
            <div className="doc-table-wrapper">
              <table className="doc-table">
                <thead>
                  <tr>
                    <th>Knowledge ID</th>
                    <th>Question</th>
                    <th>Approved Answer</th>
                    <th>Category</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {hrKnowledgeList.map((k) => (
                    <tr
                      key={k.knowledge_id}
                      className={k.status !== "approved" ? "row-inactive" : ""}
                    >
                      <td>
                        <strong>{k.knowledge_id}</strong>
                      </td>
                      <td className="doc-name" title={k.question}>
                        ❓ {k.question}
                      </td>
                      <td className="doc-name" title={k.answer}>
                        💬 {k.answer}
                      </td>
                      <td>
                        <span className="knowledge-type-chip">{k.knowledge_type}</span>
                      </td>
                      <td>
                        <span className={`badge-status status-${k.status.toLowerCase().replace("_", "-")}`}>
                          {k.status}
                        </span>
                      </td>
                      <td>
                        <button
                          className={`btn-action ${
                            k.status === "approved"
                              ? "btn-deactivate"
                              : "btn-activate"
                          }`}
                          onClick={() => toggleKnowledgeStatus(k)}
                        >
                          {k.status === "approved" ? "Deactivate" : "Activate"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* CHAT SECTION (AVAILABLE TO BOTH EMPLOYEE & HR) */}
      <section className="ucc-card chat-section">
        <h2>💬 Ask HR Policy Questions</h2>

        <div className="chat-prompt-box">
        <textarea
          className="ucc-textarea"
          placeholder="Ask anything about company HR policies (e.g. leave eligibility, reimbursement limits, flexible work)..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              askQuestion();
            }
          }}
        />

        </div>

        <div className="chat-button-group">
          <button
            className="btn-ucc-primary"
            onClick={askQuestion}
            disabled={loading}
          >
            {loading ? "Thinking..." : "Ask Question"}
          </button>
          <button className="btn-ucc-secondary" onClick={newChat}>
            New Chat / Reset Memory
          </button>
        </div>

        {responseObj && (
          <div
            className={`response-container ${
              responseObj.status === "insufficient_context"
                ? "insufficient-box"
                : responseObj.status === "conflicting_policy"
                ? "conflicting-box"
                : responseObj.status === "answered"
                ? "answered-box"
                : responseObj.status === "service_unavailable"
                ? "service-error-box"
                : "loading-box"
            }`}
          >
            <div className="response-header">
              <div className="status-indicator">
                {responseObj.status === "answered" && (
                  <span className="badge-answered">
                    ✅ Grounded Policy Answer
                  </span>
                )}
                {responseObj.status === "insufficient_context" && (
                  <span className="badge-insufficient">
                    ⚠️ Insufficient Policy Context
                  </span>
                )}
                {responseObj.status === "conflicting_policy" && (
                  <span className="badge-conflicting">
                    ⚠️ Conflicting Policy Information
                  </span>
                )}
                {responseObj.status === "service_unavailable" && (
                  <span className="badge-service-error">
                    ⏳ Service Temporarily Unavailable
                  </span>
                )}
                {responseObj.confidence_score !== undefined &&
                  responseObj.confidence_score > 0 &&
                  responseObj.status === "answered" && (
                    <span className="confidence-tag">
                      Confidence: {(responseObj.confidence_score * 100).toFixed(1)}%
                    </span>
                  )}
              </div>

              {responseObj.search_query && (
                <div className="search-query-label">
                  Search Query: <em>"{responseObj.search_query}"</em>
                </div>
              )}
            </div>

            <div className="response-body">
              <p className="response-text">{responseObj.answer}</p>
            </div>

            {/* ASK HR BUTTON: Triggered ONLY on insufficient_context for Employees */}
            {responseObj.status === "insufficient_context" && user?.role === "Employee" && (
              <div className="ask-hr-action-box">
                <p className="ask-hr-hint">
                  Would you like to escalate this directly to the HR team?
                </p>
                <button
                  className="btn-ask-hr"
                  onClick={handleAskHR}
                  disabled={submittingTicket || !!ticketSuccessMsg}
                >
                  {submittingTicket
                    ? "Submitting to HR..."
                    : "🙋‍♂️ Ask HR (Create Support Ticket)"}
                </button>
              </div>
            )}

            {ticketSuccessMsg && (
              <div className="ticket-success-alert">{ticketSuccessMsg}</div>
            )}

            {/* SOURCES SECTION */}
            {responseObj.sources && responseObj.sources.length > 0 && (
              <div className="sources-section">
                <h4>📚 Retrieved Citations:</h4>
                <div className="source-tags">
                  {responseObj.sources.map((s, idx) => (
                    <span
                      key={idx}
                      className={`source-chip ${
                        s.type === "hr_knowledge" ? "source-chip-knowledge" : "source-chip-policy"
                      }`}
                    >
                      {s.type === "hr_knowledge" ? (
                        <>👤 <strong>HR Approved Knowledge:</strong> {s.question || "Policy FAQ"}</>
                      ) : (
                        <>📄 <strong>{s.document_name}</strong> (v{s.version}) • Page {s.page}</>
                      )}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* EMPLOYEE-ONLY: MY HR REQUESTS HISTORY */}
      {user.role === "Employee" && (
        <section className="ucc-card my-requests-section">
          <h2>📋 My HR Requests ({hrRequests.length})</h2>

          {hrRequests.length === 0 ? (
            <p className="empty-state">
              You haven't submitted any HR tickets yet. If the chatbot cannot find an answer, you can click "Ask HR" above.
            </p>
          ) : (
            <div className="ticket-list">
              {hrRequests.map((req) => (
                <div key={req.request_id} className="ticket-card">
                  <div className="ticket-card-header">
                    <div>
                      <span className="ticket-id">{req.request_id}</span>
                      <span className="ticket-date">
                        {new Date(req.created_at).toLocaleString()}
                      </span>
                    </div>
                    <span className={`badge-status status-${req.status.toLowerCase().replace(" ", "-")}`}>
                      {req.status}
                    </span>
                  </div>

                  <div className="ticket-card-body">
                    <p className="ticket-question">
                      <strong>Q:</strong> {req.question}
                    </p>

                    {req.status === "Resolved" && req.hr_response ? (
                      <div className="hr-answer-box">
                        <strong>💬 HR Response:</strong>
                        <p>{req.hr_response}</p>
                        {req.resolved_at && (
                          <span className="resolved-time">
                            Resolved on: {new Date(req.resolved_at).toLocaleString()}
                          </span>
                        )}
                      </div>
                    ) : req.status === "In Progress" ? (
                      <p className="status-progress-note">
                        ⏳ HR is actively reviewing your request.
                      </p>
                    ) : (
                      <p className="status-pending-note">
                        🕒 Your request is queued for HR review.
                      </p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
      </main>

      {/* 5. CORPORATE FOOTER */}
      <footer className="ucc-corporate-footer">
        <div className="footer-inner">
          <div className="footer-copy">
            <span>© {new Date().getFullYear()} UCC Environmental. All rights reserved.</span>
          </div>
          <div className="footer-confidential">
            <span>Confidential • Internal Human Resources & AI Operations Portal</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;