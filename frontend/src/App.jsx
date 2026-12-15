import React, { useState, useEffect, Component } from "react";
import "./App.css";
import uccLogo from "./assets/ucc-logo.jpg";
import PdfHighlightViewer from "./PdfHighlightViewer";

const RAW_API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  "https://mini-rag-chatbot-production-38b351a3.up.railway.app";
const API_BASE = RAW_API_BASE.startsWith("http")
  ? RAW_API_BASE.replace(/\/+$/, "")
  : `https://${RAW_API_BASE.replace(/\/+$/, "")}`;

// Error Boundary to prevent any white screen in production
class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error("ErrorBoundary caught:", error, errorInfo);
  }

  handleReset = () => {
    localStorage.clear();
    window.location.reload();
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="cortex-canvas">
          <div className="login-modal-window" style={{ textAlign: "center" }}>
            <h2 style={{ color: "#DC2626", marginTop: 0 }}>Portal Display Recovery</h2>
            <p style={{ color: "#475569", fontSize: "14px" }}>
              A display error occurred. Please click below to reset your local session.
            </p>
            <button
              onClick={this.handleReset}
              className="cortex-btn-primary"
              style={{ marginTop: "16px" }}
            >
              🔄 Reset Session & Reload
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

function extractPdfHighlightTerms(excerpt, answer, query) {
  const stopWords = new Set([
    "this", "that", "with", "from", "have", "been", "were", "they", "will", "would",
    "their", "about", "which", "official", "policy", "document", "based", "according",
    "employee", "employees", "please", "refer", "pages", "page", "what", "when", "where",
    "which", "who", "whom", "why", "how", "does", "also", "into", "than", "then",
    "them", "some", "such", "only", "other", "should", "could", "must", "these", "those"
  ]);

  const textToScan = `${query || ""} ${answer || ""}`.toLowerCase();
  const excerptLower = (excerpt || "").toLowerCase();

  // Known multi-word domain phrases for high-precision PDF search
  const domainPhrases = [
    "standing advance",
    "internet reimbursement",
    "telephone expense",
    "earned leave",
    "sick leave",
    "casual leave",
    "marriage leave",
    "bereavement leave",
    "paternity leave",
    "maternity leave",
    "carry forward",
    "core working hours",
    "flexible work",
    "telecommuting agreement",
    "expense statement",
    "broadband connection",
    "notice period",
    "marriage card"
  ];

  const matchedPhrases = domainPhrases.filter(
    (p) => (textToScan.includes(p) || excerptLower.includes(p)) && excerptLower.includes(p)
  );

  // Extract individual keywords that appear in both textToScan and the actual page excerpt
  const words = textToScan
    .replace(/[^\w\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 4 || /^\d+$/.test(w))
    .filter((w) => !stopWords.has(w));

  const matchedWords = words.filter((w) => excerptLower.includes(w));

  const allTerms = Array.from(new Set([...matchedPhrases, ...matchedWords]));
  return allTerms.slice(0, 6);
}

function renderHighlightedExcerpt(excerpt, answer) {
  if (!excerpt) {
    return (
      <p className="excerpt-text">
        <em>Referenced from official policy document.</em>
      </p>
    );
  }
  return <p className="excerpt-text">{excerpt}</p>;
}

function MainApp() {
  const [token, setToken] = useState(localStorage.getItem("token") || "");
  const [user, setUser] = useState(() => {
    try {
      const saved = localStorage.getItem("user");
      if (!saved) return null;
      const parsed = JSON.parse(saved);
      if (parsed && typeof parsed === "object") return parsed;
      return { username: String(saved), role: "Employee" };
    } catch {
      return null;
    }
  });

  // Login & Portal form state
  const [authPortal, setAuthPortal] = useState("employee"); // "employee" | "hr"
  const [authMode, setAuthMode] = useState("login"); // "login" | "signup"

  // Employee Sign In / Sign Up fields (No email for employee!)
  const [employeeId, setEmployeeId] = useState("");
  const [employeeName, setEmployeeName] = useState("");
  const [employeePassword, setEmployeePassword] = useState("");

  // HR Login fields (Corporate Email)
  const [hrEmail, setHrEmail] = useState("");
  const [hrPassword, setHrPassword] = useState("");

  // Status & error state
  const [authError, setAuthError] = useState("");
  const [authSuccessMsg, setAuthSuccessMsg] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);

  // Main app state
  const [documents, setDocuments] = useState([]);
  const [hrRequests, setHrRequests] = useState([]);
  const [question, setQuestion] = useState("");
  const [responseObj, setResponseObj] = useState(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");

  // Navigation & UI state
  const [activeTab, setActiveTab] = useState("chat"); // 'chat' | 'documents' | 'queue' | 'knowledge' | 'requests' | 'policies'
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [recentQueries, setRecentQueries] = useState([
    "How many days of Earned Leave do employees get?",
    "Can it be carried forward?",
    "Where can I claim internet reimbursement?",
    "What are the telecommuting guidelines?"
  ]);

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

  // Citation Viewer Modal state
  const [selectedCitation, setSelectedCitation] = useState(null);
  const [pdfHighlightTerm, setPdfHighlightTerm] = useState("");
  const [pdfCustomSearch, setPdfCustomSearch] = useState("");

  const authHeaders = {
    Authorization: `Bearer ${token}`,
  };

  const handleLogout = () => {
    setToken("");
    setUser(null);
    localStorage.removeItem("token");
    localStorage.removeItem("user");
    setDocuments([]);
    setHrRequests([]);
    setHrKnowledgeList([]);
    setSelectedCitation(null);
    setQuestion("");
    setResponseObj(null);
    setStatusMessage("");
    setActiveTab("chat");
  };

  const executeLogin = async (identifier, password) => {
    setAuthError("");
    setAuthSuccessMsg("");
    setAuthSubmitting(true);

    try {
      const res = await fetch(`${API_BASE}/login`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          username: identifier.trim(),
          password: password,
        }),
      });

      const data = await res.json();
      if (res.ok) {
        setToken(data.access_token);
        setUser(data.user);
        localStorage.setItem("token", data.access_token);
        localStorage.setItem("user", JSON.stringify(data.user));
        setEmployeeId("");
        setEmployeePassword("");
        setHrEmail("");
        setHrPassword("");
      } else {
        let msg = "Authentication failed. Please verify credentials.";
        if (typeof data.detail === "string") {
          msg = data.detail;
        } else if (Array.isArray(data.detail) && data.detail[0]?.msg) {
          msg = data.detail[0].msg;
        }
        setAuthError(msg);
      }
    } catch (error) {
      console.error("Login request error:", error);
      setAuthError("Could not reach backend service. Please try again shortly.");
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleEmployeeLogin = async (e) => {
    if (e) e.preventDefault();
    if (!employeeId.trim()) {
      setAuthError("Please enter your Employee ID (e.g. EMP-001).");
      return;
    }
    if (!employeePassword) {
      setAuthError("Please enter your password.");
      return;
    }
    await executeLogin(employeeId.trim(), employeePassword);
  };

  const handleEmployeeSignup = async (e) => {
    if (e) e.preventDefault();
    if (!employeeId.trim()) {
      setAuthError("Please enter an Employee ID (e.g. EMP-105).");
      return;
    }
    if (!employeeName.trim()) {
      setAuthError("Please enter your full name.");
      return;
    }
    if (!employeePassword || employeePassword.length < 4) {
      setAuthError("Password must be at least 4 characters.");
      return;
    }

    setAuthError("");
    setAuthSuccessMsg("");
    setAuthSubmitting(true);

    try {
      const res = await fetch(`${API_BASE}/signup`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          employee_id: employeeId.trim().toUpperCase(),
          name: employeeName.trim(),
          password: employeePassword,
        }),
      });

      const data = await res.json();
      if (res.ok) {
        // Successfully registered! Directly authenticate and log in
        setToken(data.access_token);
        setUser(data.user);
        localStorage.setItem("token", data.access_token);
        localStorage.setItem("user", JSON.stringify(data.user));
        setEmployeeId("");
        setEmployeeName("");
        setEmployeePassword("");
      } else {
        let msg = "Could not register employee.";
        if (typeof data.detail === "string") {
          msg = data.detail;
        } else if (Array.isArray(data.detail) && data.detail[0]?.msg) {
          msg = data.detail[0].msg;
        }
        setAuthError(msg);
      }
    } catch (error) {
      console.error("Employee signup error:", error);
      setAuthError("Could not reach backend service. Please try again shortly.");
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleHrLogin = async (e) => {
    if (e) e.preventDefault();
    if (!hrEmail.trim()) {
      setAuthError("Please enter your corporate HR email.");
      return;
    }
    if (!hrPassword) {
      setAuthError("Please enter your HR password.");
      return;
    }
    await executeLogin(hrEmail.trim(), hrPassword);
  };

  const quickLogin = async (identifier, password, portal = "employee") => {
    setAuthPortal(portal);
    setAuthMode("login");
    if (portal === "employee") {
      setEmployeeId(identifier);
      setEmployeePassword(password);
    } else {
      setHrEmail(identifier);
      setHrPassword(password);
    }
    await executeLogin(identifier, password);
  };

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
        setDocuments(Array.isArray(data.documents) ? data.documents : []);
      }
    } catch (error) {
      console.error("Failed to load documents:", error);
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
        setHrRequests(Array.isArray(data.requests) ? data.requests : []);
      }
    } catch (error) {
      console.error("Failed to load HR requests:", error);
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
        setHrKnowledgeList(Array.isArray(data.knowledge) ? data.knowledge : []);
      }
    } catch (error) {
      console.error("Failed to load HR knowledge base:", error);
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
        setStatusMessage(`✅ ${data.message}`);
        fetchHrKnowledge();
      } else {
        alert(data.detail || "Failed to update HR knowledge status.");
      }
    } catch (error) {
      console.error("Failed to update HR knowledge status:", error);
    }
  };

  useEffect(() => {
    if (token && user) {
      fetchDocuments();
      fetchHrRequests();
      if (user.role === "HR") {
        fetchHrKnowledge();
      }
    }
  }, [token, user]);

  const uploadFile = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setUploading(true);
    setStatusMessage("Ingesting and vector-indexing document chunks in ChromaDB...");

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
        setStatusMessage(`✅ ${data.message} (${data.chunks} chunks created).`);
        fetchDocuments();
      } else {
        setStatusMessage(`❌ Upload failed: ${data.detail || "Unknown error"}`);
      }
    } catch (error) {
      console.error(error);
      setStatusMessage("❌ Network error connecting to upload endpoint.");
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
        setStatusMessage(`✅ ${data.message}`);
        fetchDocuments();
      }
    } catch (error) {
      console.error("Failed to update status:", error);
    }
  };

  const downloadDocument = async (doc) => {
    if (!doc || !doc.document_id) return;
    try {
      setStatusMessage(`⏳ Preparing download for "${doc.document_name}"...`);
      const res = await fetch(`${API_BASE}/documents/${doc.document_id}/download`, {
        headers: authHeaders,
      });

      if (res.status === 401) {
        handleLogout();
        return;
      }

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        alert(err.detail || "Failed to download document.");
        setStatusMessage("");
        return;
      }

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = doc.document_name || "policy.pdf";
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
      setStatusMessage(`✅ Downloaded: ${doc.document_name}`);
      setTimeout(() => setStatusMessage(""), 4000);
    } catch (error) {
      console.error("Download error:", error);
      alert("Failed to download document file.");
      setStatusMessage("");
    }
  };

  const askQuestion = async (overrideQ) => {
    const targetQuestion = (typeof overrideQ === "string" ? overrideQ : question).trim();
    if (!targetQuestion) return;

    if (overrideQ && typeof overrideQ === "string") {
      setQuestion(overrideQ);
    }

    // Add to recent queries list
    setRecentQueries((prev) => [targetQuestion, ...prev.filter((q) => q !== targetQuestion)].slice(0, 8));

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
          question: targetQuestion,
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
        const ticketNum = String(data.request?.request_id || "NEW").replace(/^REQ-/, "").replace(/^#/, "");
        setTicketSuccessMsg(
          `✅ Ticket #${ticketNum} has been submitted to HR. Track status in 'My HR Requests'.`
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
        const ticketNum = String(selectedTicket.request_id || "").replace(/^REQ-/, "").replace(/^#/, "");
        setStatusMessage(
          `✅ Response submitted for Ticket #${ticketNum}${knowMsg}`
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
    setSelectedCitation(null);
    setTicketSuccessMsg("");
    setActiveTab("chat");
  };

  const openCitationPopup = (citation) => {
    let docId = citation.document_id;
    if (!docId && citation.document_name) {
      const match = docList.find((d) => d.document_name === citation.document_name);
      if (match) docId = match.document_id;
    }
    const terms = extractPdfHighlightTerms(
      citation.excerpt,
      responseObj ? responseObj.answer : "",
      responseObj ? responseObj.query : ""
    );
    const defaultHighlight = terms.length > 0 ? terms[0] : "";
    setPdfHighlightTerm(defaultHighlight);
    setPdfCustomSearch(defaultHighlight);
    setSelectedCitation({
      ...citation,
      document_id: docId,
      answer: responseObj ? responseObj.answer : "",
      highlightTerms: terms,
    });
  };

  const suggestionCards = [
    {
      title: "Earned Leave",
      desc: "Annual entitlement and probation rules",
      prompt: "How many days of Earned Leave do employees get?",
      icon: "🏖️",
    },
    {
      title: "Leave Carry Forward",
      desc: "Maximum accumulation limits and carryover",
      prompt: "Can Earned Leave be carried forward to next year?",
      icon: "🔄",
    },
    {
      title: "Telecommuting (WFH)",
      desc: "Work from home hours and cadence",
      prompt: "What are the rules for Work From Home / Telecommuting?",
      icon: "🏠",
    },
    {
      title: "Internet Reimbursement",
      desc: "Broadband and telephone claim rules",
      prompt: "Where can I claim internet reimbursement?",
      icon: "🌐",
    },
  ];

  // ============================================================
  // LOGIN & SIGN UP PORTAL (Floating Cortex-Style Canvas + UCC Brand)
  // ============================================================
  if (!token || !user) {
    return (
      <div className="cortex-canvas">
        <div className="login-modal-window">
          <div className="login-header-section">
            <div className="login-brand-logo-wrap">
              <img src={uccLogo} alt="UCC Environmental" className="ucc-login-logo" />
            </div>
            <h1 className="login-portal-title">HR Policy Intelligence Hub</h1>
            <p className="login-portal-subtitle">
              Access verified policy Q&A, leave guidelines, and employee self-service.
            </p>

            {/* PORTAL SWITCHER: EMPLOYEE vs HR ADMIN */}
            <div className="auth-portal-selector">
              <button
                type="button"
                className={`auth-portal-btn ${authPortal === "employee" ? "active" : ""}`}
                onClick={() => {
                  setAuthPortal("employee");
                  setAuthError("");
                  setAuthSuccessMsg("");
                }}
              >
                👤 Employee Portal
              </button>
              <button
                type="button"
                className={`auth-portal-btn ${authPortal === "hr" ? "active" : ""}`}
                onClick={() => {
                  setAuthPortal("hr");
                  setAuthError("");
                  setAuthSuccessMsg("");
                }}
              >
                🛡️ HR Admin Portal
              </button>
            </div>
          </div>

          {/* EMPLOYEE PORTAL VIEW */}
          {authPortal === "employee" && (
            <div className="portal-content-box">
              {/* SUB-TABS: SIGN IN vs SIGN UP */}
              <div className="auth-mode-switch">
                <button
                  type="button"
                  className={`auth-mode-pill ${authMode === "login" ? "active" : ""}`}
                  onClick={() => {
                    setAuthMode("login");
                    setAuthError("");
                    setAuthSuccessMsg("");
                  }}
                >
                  Sign In
                </button>
                <button
                  type="button"
                  className={`auth-mode-pill ${authMode === "signup" ? "active" : ""}`}
                  onClick={() => {
                    setAuthMode("signup");
                    setAuthError("");
                    setAuthSuccessMsg("");
                  }}
                >
                  Sign Up (New Employee)
                </button>
              </div>

              {authMode === "login" ? (
                /* EMPLOYEE SIGN IN FORM */
                <form onSubmit={handleEmployeeLogin} className="cortex-form">
                  <div className="cortex-input-group">
                    <label>Employee ID</label>
                    <input
                      type="text"
                      placeholder="e.g. EMP-001 or EMP-101"
                      value={employeeId}
                      onChange={(e) => setEmployeeId(e.target.value)}
                      autoFocus
                      required
                    />
                  </div>

                  <div className="cortex-input-group">
                    <label>Password</label>
                    <input
                      type="password"
                      placeholder="Enter password"
                      value={employeePassword}
                      onChange={(e) => setEmployeePassword(e.target.value)}
                      required
                    />
                  </div>

                  {authError && <div className="cortex-error-alert">{String(authError)}</div>}
                  {authSuccessMsg && <div className="cortex-success-alert">{String(authSuccessMsg)}</div>}

                  <button type="submit" className="cortex-btn-primary" disabled={authSubmitting}>
                    {authSubmitting ? "Signing in..." : "Sign In to Employee Portal"}
                  </button>

                  <div className="auth-switch-link-wrap">
                    <span>New employee? </span>
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => {
                        setAuthMode("signup");
                        setAuthError("");
                        setAuthSuccessMsg("");
                      }}
                    >
                      Create account here →
                    </button>
                  </div>
                </form>
              ) : (
                /* EMPLOYEE SIGN UP FORM */
                <form onSubmit={handleEmployeeSignup} className="cortex-form">
                  <div className="cortex-input-group">
                    <label>Employee ID</label>
                    <input
                      type="text"
                      placeholder="e.g. EMP-105"
                      value={employeeId}
                      onChange={(e) => setEmployeeId(e.target.value)}
                      autoFocus
                      required
                    />
                  </div>

                  <div className="cortex-input-group">
                    <label>Full Name</label>
                    <input
                      type="text"
                      placeholder="e.g. Rahul Sharma"
                      value={employeeName}
                      onChange={(e) => setEmployeeName(e.target.value)}
                      required
                    />
                  </div>

                  <div className="cortex-input-group">
                    <label>Password</label>
                    <input
                      type="password"
                      placeholder="Create password (min 4 chars)"
                      value={employeePassword}
                      onChange={(e) => setEmployeePassword(e.target.value)}
                      required
                    />
                  </div>

                  {authError && <div className="cortex-error-alert">{String(authError)}</div>}
                  {authSuccessMsg && <div className="cortex-success-alert">{String(authSuccessMsg)}</div>}

                  <button type="submit" className="cortex-btn-primary" disabled={authSubmitting}>
                    {authSubmitting ? "Registering..." : "Create Employee Account"}
                  </button>

                  <div className="auth-switch-link-wrap">
                    <span>Already have an Employee ID? </span>
                    <button
                      type="button"
                      className="auth-link-btn"
                      onClick={() => {
                        setAuthMode("login");
                        setAuthError("");
                        setAuthSuccessMsg("");
                      }}
                    >
                      Sign in here →
                    </button>
                  </div>
                </form>
              )}

              {/* EMPLOYEE DEMO LOGIN */}
              <div className="login-quick-demo-box">
                <span className="quick-demo-label">Dev Quick Login:</span>
                <div className="quick-demo-buttons single-btn">
                  <button
                    type="button"
                    className="cortex-btn-quick"
                    disabled={authSubmitting}
                    onClick={() => quickLogin("EMP-001", "employee123", "employee")}
                  >
                    👤 Employee Demo (EMP-001)
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* HR ADMIN PORTAL VIEW */}
          {authPortal === "hr" && (
            <div className="portal-content-box">
              <p className="hr-portal-notice">
                Official HR Administrator sign in. Requires corporate email authentication.
              </p>

              <form onSubmit={handleHrLogin} className="cortex-form">
                <div className="cortex-input-group">
                  <label>Corporate HR Email</label>
                  <input
                    type="email"
                    placeholder="e.g. hr@example.com"
                    value={hrEmail}
                    onChange={(e) => setHrEmail(e.target.value)}
                    autoFocus
                    required
                  />
                </div>

                <div className="cortex-input-group">
                  <label>Password</label>
                  <input
                    type="password"
                    placeholder="Enter HR password"
                    value={hrPassword}
                    onChange={(e) => setHrPassword(e.target.value)}
                    required
                  />
                </div>

                {authError && <div className="cortex-error-alert">{String(authError)}</div>}

                <button type="submit" className="cortex-btn-primary" disabled={authSubmitting}>
                  {authSubmitting ? "Signing in..." : "Sign In as HR Administrator"}
                </button>
              </form>

              {/* HR DEMO LOGIN */}
              <div className="login-quick-demo-box">
                <span className="quick-demo-label">Dev Quick Login:</span>
                <div className="quick-demo-buttons single-btn">
                  <button
                    type="button"
                    className="cortex-btn-quick"
                    disabled={authSubmitting}
                    onClick={() => quickLogin("hr@example.com", "hr123", "hr")}
                  >
                    🛡️ HR Admin Demo (hr@example.com)
                  </button>
                </div>
              </div>
            </div>
          )}

          <div className="login-card-footer">
            <span>© {new Date().getFullYear()} UCC Environmental • Internal HR Operations</span>
          </div>
        </div>
      </div>
    );
  }

  // ============================================================
  // AUTHENTICATED APP SCREEN (Floating Cortex Sidebar Layout)
  // ============================================================
  const isHR = user?.role === "HR";
  const docList = Array.isArray(documents) ? documents : [];
  const reqList = Array.isArray(hrRequests) ? hrRequests : [];
  const knowList = Array.isArray(hrKnowledgeList) ? hrKnowledgeList : [];

  const activeCount = docList.filter((d) => d && d.status === "active").length;
  const pendingCount = reqList.filter((r) => r && r.status === "Pending").length;
  const approvedKnowledgeCount = knowList.filter((k) => k && k.status === "approved").length;

  const usernameStr =
    user && typeof user === "object" && user.username
      ? String(user.username)
      : typeof user === "string"
      ? user
      : "User";

  const userEmpId = user?.employee_id || (!usernameStr.includes("@") ? usernameStr : null);
  const userFullName = user?.name || user?.full_name || (!usernameStr.includes("@") ? usernameStr : usernameStr.split("@")[0]);
  const displayName = isHR ? (usernameStr.includes("@") ? usernameStr.split("@")[0] : usernameStr) : userFullName;
  const roleName = user?.role || (isHR ? "HR" : "Employee");
  const avatarLetter = (displayName.charAt(0) || "U").toUpperCase();

  return (
    <div className="cortex-canvas">
      <div className="cortex-window">
        {/* LEFT SIDEBAR (Matching Cortex UI) */}
        <aside className={`cortex-sidebar ${sidebarCollapsed ? "collapsed" : ""}`}>
          <div className="sidebar-top">
            <div className="sidebar-brand">
              <img src={uccLogo} alt="UCC Environmental" className="sidebar-logo" />
              <button
                className="btn-collapse"
                onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
                title="Toggle Sidebar"
              >
                ◫
              </button>
            </div>

            <button className="btn-new-chat" onClick={newChat}>
              <span className="plus-icon">＋</span> New chat
            </button>

            <div className="sidebar-search-box">
              <span className="search-icon">🔍</span>
              <input
                type="text"
                placeholder="Search..."
                value={question}
                onChange={(e) => {
                  setQuestion(e.target.value);
                  if (activeTab !== "chat") setActiveTab("chat");
                }}
              />
              <span className="kbd-shortcut">↵</span>
            </div>

            {/* NAVIGATION LINKS */}
            <nav className="sidebar-nav">
              <button
                className={`nav-item ${activeTab === "chat" ? "active" : ""}`}
                onClick={() => setActiveTab("chat")}
              >
                <span className="nav-icon">💬</span>
                <span className="nav-label">Policy Assistant</span>
              </button>

              {isHR ? (
                <>
                  <button
                    className={`nav-item ${activeTab === "documents" ? "active" : ""}`}
                    onClick={() => setActiveTab("documents")}
                  >
                    <span className="nav-icon">📚</span>
                    <span className="nav-label">Documents</span>
                    <span className="nav-count-badge">{activeCount}</span>
                  </button>

                  <button
                    className={`nav-item ${activeTab === "queue" ? "active" : ""}`}
                    onClick={() => setActiveTab("queue")}
                  >
                    <span className="nav-icon">📥</span>
                    <span className="nav-label">Request Queue</span>
                    {pendingCount > 0 && <span className="nav-count-badge badge-alert">{pendingCount}</span>}
                  </button>

                  <button
                    className={`nav-item ${activeTab === "knowledge" ? "active" : ""}`}
                    onClick={() => setActiveTab("knowledge")}
                  >
                    <span className="nav-icon">📖</span>
                    <span className="nav-label">Knowledge Base</span>
                    <span className="nav-count-badge">{approvedKnowledgeCount}</span>
                  </button>
                </>
              ) : (
                <>
                  <button
                    className={`nav-item ${activeTab === "requests" ? "active" : ""}`}
                    onClick={() => setActiveTab("requests")}
                  >
                    <span className="nav-icon">📋</span>
                    <span className="nav-label">My HR Requests</span>
                    {reqList.length > 0 && <span className="nav-count-badge">{reqList.length}</span>}
                  </button>

                  <button
                    className={`nav-item ${activeTab === "policies" ? "active" : ""}`}
                    onClick={() => setActiveTab("policies")}
                  >
                    <span className="nav-icon">📄</span>
                    <span className="nav-label">Active Policies</span>
                    <span className="nav-count-badge">{activeCount}</span>
                  </button>
                </>
              )}
            </nav>

            {/* RECENT INQUIRIES LIST (Cortex Sidebar Feature) */}
            <div className="sidebar-history-section">
              <span className="history-label">RECENT INQUIRIES</span>
              <div className="history-list">
                {recentQueries.map((q, idx) => (
                  <button
                    key={idx}
                    className="history-item"
                    onClick={() => {
                      setActiveTab("chat");
                      askQuestion(q);
                    }}
                    title={q}
                  >
                    <span className="history-bullet">•</span>
                    <span className="history-text">{q}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* SIDEBAR FOOTER (USER PROFILE CARD) */}
          <div className="sidebar-footer">
            <div className="user-profile-widget">
              <div className="user-avatar-circle">
                {avatarLetter}
              </div>
              <div className="user-details">
                <span className="user-display-name">{displayName}</span>
                <span className="user-role-tag">
                  {isHR ? "HR Admin" : (userEmpId ? `ID: ${userEmpId}` : "Employee")}
                </span>
              </div>
              <button className="btn-profile-logout" onClick={handleLogout} title="Sign Out">
                🚪
              </button>
            </div>
          </div>
        </aside>

        {/* RIGHT MAIN WORKSPACE CANVAS */}
        <main className="cortex-main">
          {/* TOP CANVAS TOOLBAR */}
          <header className="cortex-topbar">
            <div className="topbar-left">
              <div className="engine-status-pill">
                <span className="status-dot"></span>
                <span className="engine-name">UCC Grounded Policy Engine</span>
                <span className="speed-tag">⚡ Sub-3s</span>
              </div>
            </div>

            <div className="topbar-right">
              {statusMessage && <span className="topbar-status-msg">{statusMessage}</span>}
              <button className="btn-topbar-action" onClick={newChat} title="Reset Chat Memory">
                🔄 Reset Chat
              </button>
              <div className={`topbar-role-badge role-${roleName.toLowerCase()}`}>
                {isHR ? "🛡️ HR Administrator" : `👤 ${displayName}${userEmpId ? ` • ${userEmpId}` : ""}`}
              </div>
            </div>
          </header>

          {/* MAIN CONTENT AREA */}
          <div className="cortex-content-scroll">
            {/* VIEW 1: CHAT / POLICY ASSISTANT */}
            {activeTab === "chat" && (
              <div className="chat-view-container">
                {/* WELCOME HERO & 3D GLOWING ORB (Shown when chat is fresh) */}
                {!responseObj && (
                  <div className="welcome-hero-section">
                    <div className="ucc-orb-container">
                      <div className="ucc-orb"></div>
                    </div>
                    <h1 className="welcome-greeting">
                      Hello, <span className="greeting-name">{displayName}</span>
                    </h1>
                    <p className="welcome-tagline">How can I assist you with company policies today?</p>
                  </div>
                )}

                {/* CENTRAL FLOATING PROMPT BOX */}
                <div className="cortex-prompt-card">
                  <textarea
                    className="cortex-textarea"
                    placeholder="Ask anything about UCC HR policies (leave rules, reimbursements, telecommuting, probation)..."
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        askQuestion();
                      }
                    }}
                    rows={responseObj ? 2 : 3}
                  />

                  <div className="cortex-prompt-toolbar">
                    <div className="toolbar-left-tags">
                      <span className="tool-chip">🔍 Deep Semantic Search</span>
                      <span className="tool-chip">📄 Verified Citations</span>
                    </div>

                    <div className="toolbar-right-actions">
                      <button
                        className="btn-send-question"
                        onClick={() => askQuestion()}
                        disabled={loading || !question.trim()}
                      >
                        {loading ? "Searching..." : "Ask Question ➔"}
                      </button>
                    </div>
                  </div>
                </div>

                {/* QUICK SUGGESTIONS GRID (Shown when no response yet) */}
                {!responseObj && (
                  <div className="cortex-suggestions-grid">
                    {suggestionCards.map((card, idx) => (
                      <div
                        key={idx}
                        className="suggestion-card"
                        onClick={() => askQuestion(card.prompt)}
                      >
                        <div className="suggestion-icon">{card.icon}</div>
                        <div className="suggestion-info">
                          <h4 className="suggestion-title">{card.title}</h4>
                          <p className="suggestion-desc">{card.desc}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* AI RESPONSE DISPLAY CONTAINER */}
                {responseObj && (
                  <div
                    className={`cortex-response-card ${
                      responseObj.status === "insufficient_context"
                        ? "card-insufficient"
                        : responseObj.status === "conflicting_policy"
                        ? "card-conflicting"
                        : responseObj.status === "answered"
                        ? "card-answered"
                        : "card-loading"
                    }`}
                  >
                    <div className="card-response-header">
                      <div className="response-status-badge">
                        {responseObj.status === "answered" && (
                          <span className="status-pill pill-answered">✅ Grounded Policy Answer</span>
                        )}
                        {responseObj.status === "insufficient_context" && (
                          <span className="status-pill pill-insufficient">⚠️ Insufficient Policy Context</span>
                        )}
                        {responseObj.status === "conflicting_policy" && (
                          <span className="status-pill pill-conflicting">⚠️ Conflicting Policy Information</span>
                        )}
                        {responseObj.status === "service_unavailable" && (
                          <span className="status-pill pill-error">⏳ Service Temporarily Unavailable</span>
                        )}
                        {responseObj.confidence_score !== undefined &&
                          responseObj.confidence_score > 0 &&
                          responseObj.status === "answered" && (
                            <span className="confidence-pill">
                              Confidence: {(responseObj.confidence_score * 100).toFixed(1)}%
                            </span>
                          )}
                      </div>

                      {responseObj.search_query && (
                        <div className="query-pill">
                          Search Query: <em>"{responseObj.search_query}"</em>
                        </div>
                      )}
                    </div>

                    <div className="card-response-body">
                      <p className="response-paragraph">{responseObj.answer}</p>
                    </div>

                    {/* ASK HR DIRECT ESCALATION BUTTON */}
                    {responseObj.status === "insufficient_context" && roleName === "Employee" && (
                      <div className="ask-hr-escalation-banner">
                        <div className="escalation-text">
                          <strong>Need confirmation from HR?</strong>
                          <p>Submit this inquiry directly to the HR Support Queue for an official review.</p>
                        </div>
                        <button
                          className="btn-escalate-hr"
                          onClick={handleAskHR}
                          disabled={submittingTicket || !!ticketSuccessMsg}
                        >
                          {submittingTicket ? "Submitting..." : "🙋‍♂️ Ask HR (Create Support Ticket)"}
                        </button>
                      </div>
                    )}

                    {ticketSuccessMsg && (
                      <div className="ticket-confirmation-alert">{ticketSuccessMsg}</div>
                    )}

                    {/* RETRIEVED SOURCES CITATIONS */}
                    {Array.isArray(responseObj.sources) && responseObj.sources.length > 0 && (
                      <div className="citations-tray">
                        <span className="citations-heading">📚 Verified Supporting Citations (Click to view page & highlighted answer):</span>
                        <div className="citations-chips-wrap">
                          {responseObj.sources.map((s, idx) => {
                            const isKnowledge = s.type === "hr_knowledge";
                            return (
                              <span
                                key={idx}
                                className={`citation-chip ${
                                  isKnowledge ? "chip-knowledge" : "chip-policy chip-clickable"
                                }`}
                                onClick={() => openCitationPopup(s)}
                                title={
                                  isKnowledge
                                    ? "Click to view verified HR Knowledge answer"
                                    : `Click to view highlighted answer & PDF Page ${s.page}`
                                }
                              >
                                {isKnowledge ? (
                                  <>👤 <strong>HR Approved Knowledge:</strong> {s.question || "Policy FAQ"} 🔍</>
                                ) : (
                                  <>📄 <strong>{s.document_name}</strong> (v{s.version}) • Page {s.page} 🔍</>
                                )}
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* VIEW 2: HR DOCUMENT MANAGEMENT (HR Role) */}
            {activeTab === "documents" && isHR && (
              <div className="dashboard-view-container">
                <div className="dashboard-header-row">
                  <div>
                    <h2 className="dashboard-title">📚 Official Document Governance</h2>
                    <p className="dashboard-desc">
                      Manage official HR policy PDFs. Uploading new versions automatically indexes chunks in ChromaDB.
                    </p>
                  </div>

                  <label className={`btn-upload-file ${uploading ? "disabled" : ""}`}>
                    {uploading ? "Uploading & Indexing..." : "➕ Upload Policy PDF"}
                    <input
                      type="file"
                      accept=".pdf"
                      onChange={uploadFile}
                      disabled={uploading}
                      style={{ display: "none" }}
                    />
                  </label>
                </div>

                {docList.length === 0 ? (
                  <div className="dashboard-empty-card">
                    <p>No documents uploaded yet. Upload your first company policy PDF above.</p>
                  </div>
                ) : (
                  <div className="cortex-table-card">
                    <table className="cortex-table table-documents">
                      <thead>
                        <tr>
                          <th className="col-doc-name">Document Name</th>
                          <th className="col-doc-ver col-center">Version</th>
                          <th className="col-doc-chunks col-center">Chunks</th>
                          <th className="col-doc-date">Uploaded</th>
                          <th className="col-doc-status col-center">Status</th>
                          <th className="col-doc-action col-center">Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {docList.map((doc) => (
                          <tr key={doc.document_id} className={doc.status === "inactive" ? "row-muted" : ""}>
                            <td className="cell-doc-name col-doc-name" title={`Click to download ${doc.document_name}`}>
                              <button
                                className="btn-doc-link"
                                onClick={() => downloadDocument(doc)}
                                title={`Download ${doc.document_name}`}
                              >
                                📄 {doc.document_name}
                              </button>
                            </td>
                            <td className="col-doc-ver col-center">v{doc.version}</td>
                            <td className="col-doc-chunks col-center">{doc.number_of_chunks}</td>
                            <td className="col-doc-date">{new Date(doc.uploaded_at).toLocaleDateString()}</td>
                            <td className="col-doc-status col-center">
                              <span className={`status-pill pill-${doc.status}`}>{doc.status}</span>
                            </td>
                            <td className="col-doc-action col-center">
                              <button
                                className={`btn-table-action ${doc.status === "active" ? "btn-deact" : "btn-act"}`}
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
              </div>
            )}

            {/* VIEW 3: HR REQUEST QUEUE (HR Role) */}
            {activeTab === "queue" && isHR && (
              <div className="dashboard-view-container">
                <div className="dashboard-header-row">
                  <div>
                    <h2 className="dashboard-title">📥 Employee Requests Queue</h2>
                    <p className="dashboard-desc">
                      Review escalated inquiries, deliver official HR responses, and optionally publish verified Q&A into the reusable knowledge base.
                    </p>
                  </div>
                </div>

                {reqList.length === 0 ? (
                  <div className="dashboard-empty-card">
                    <p>No employee requests in the queue right now.</p>
                  </div>
                ) : (
                  <div className="cortex-table-card">
                    <table className="cortex-table table-queue">
                      <thead>
                        <tr>
                          <th className="col-q-id">Ticket ID</th>
                          <th className="col-q-emp">Employee</th>
                          <th className="col-q-desc">Question</th>
                          <th className="col-q-date">Date</th>
                          <th className="col-q-status col-center">Status</th>
                          <th className="col-q-action col-center">Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {reqList.map((req) => (
                          <tr key={req.request_id}>
                            <td className="cell-code col-q-id">
                              <strong>#{String(req.request_id).replace(/^REQ-/, "").replace(/^#/, "")}</strong>
                            </td>
                            <td className="col-q-emp cell-doc-name" title={req.employee_username}>{req.employee_username}</td>
                            <td className="cell-doc-name col-q-desc" title={req.question}>
                              {req.question}
                            </td>
                            <td className="col-q-date">{new Date(req.created_at).toLocaleDateString()}</td>
                            <td className="col-q-status col-center">
                              <span className={`status-pill pill-${req.status ? req.status.toLowerCase().replace(" ", "-") : "pending"}`}>
                                {req.status}
                              </span>
                            </td>
                            <td className="col-q-action col-center">
                              <button
                                className="btn-table-action btn-review"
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

                {/* MODAL / CARD TO RESPOND */}
                {selectedTicket && (
                  <div className="cortex-modal-overlay">
                    <div className="cortex-modal-box">
                      <div className="modal-top">
                        <h3>✍️ Review & Respond: Ticket #{String(selectedTicket.request_id).replace(/^REQ-/, "").replace(/^#/, "")}</h3>
                        <button className="btn-modal-close" onClick={() => setSelectedTicket(null)}>
                          ✕
                        </button>
                      </div>

                      <div className="modal-info-grid">
                        <div>
                          <strong>Employee:</strong> {selectedTicket.employee_username}
                        </div>
                        <div>
                          <strong>Status:</strong> {selectedTicket.status}
                        </div>
                        <div className="grid-full">
                          <strong>Employee Question:</strong>
                          <div className="question-quote">"{selectedTicket.question}"</div>
                        </div>
                        {selectedTicket.retrieved_context && (
                          <div className="grid-full">
                            <strong>RAG Retrieved Context:</strong>
                            <pre className="context-pre">{selectedTicket.retrieved_context}</pre>
                          </div>
                        )}
                      </div>

                      <form onSubmit={submitHRResponse} className="modal-response-form">
                        <label>
                          <strong>Official HR Response:</strong>
                        </label>
                        <textarea
                          rows="4"
                          placeholder="Type the official HR response here..."
                          value={hrAnswerText}
                          onChange={(e) => setHrAnswerText(e.target.value)}
                          required
                        />

                        <div className="checkbox-row">
                          <label className="checkbox-inline">
                            <input
                              type="checkbox"
                              checked={saveAsKnowledge}
                              onChange={(e) => setSaveAsKnowledge(e.target.checked)}
                            />
                            <span>💾 <strong>Index as Reusable HR Knowledge</strong> (Available for future automated Q&A)</span>
                          </label>
                        </div>

                        {saveAsKnowledge && (
                          <div className="select-row">
                            <label>Knowledge Category:</label>
                            <select
                              value={knowledgeTypeChoice}
                              onChange={(e) => setKnowledgeTypeChoice(e.target.value)}
                            >
                              <option value="general_policy">General Policy</option>
                              <option value="general_hr_information">General HR Information</option>
                              <option value="employee_specific">Employee Specific (Personal Confidential)</option>
                            </select>
                          </div>
                        )}

                        <div className="modal-actions-row">
                          <div className="select-row">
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

                          <button type="submit" className="cortex-btn-primary" disabled={respondingToTicket}>
                            {respondingToTicket ? "Saving..." : "Submit Response ✅"}
                          </button>
                        </div>
                      </form>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* VIEW 4: HR REUSABLE KNOWLEDGE BASE (HR Role) */}
            {activeTab === "knowledge" && isHR && (
              <div className="dashboard-view-container">
                <div className="dashboard-header-row">
                  <div>
                    <h2 className="dashboard-title">📖 Reusable HR Knowledge Base</h2>
                    <p className="dashboard-desc">
                      Verified answers indexed in ChromaDB that supplement official policy PDFs for instant automated employee resolution.
                    </p>
                  </div>
                </div>

                {knowList.length === 0 ? (
                  <div className="dashboard-empty-card">
                    <p>No knowledge entries saved yet. When resolving employee requests, check 'Index as Reusable Knowledge'.</p>
                  </div>
                ) : (
                  <div className="cortex-table-card">
                    <table className="cortex-table table-knowledge">
                      <thead>
                        <tr>
                          <th className="col-know-id">Knowledge ID</th>
                          <th className="col-know-q">Question</th>
                          <th className="col-know-ans">Approved Answer</th>
                          <th className="col-know-cat col-center">Category</th>
                          <th className="col-know-status col-center">Status</th>
                          <th className="col-know-action col-center">Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {knowList.map((k) => (
                          <tr key={k.knowledge_id} className={k.status !== "approved" ? "row-muted" : ""}>
                            <td className="cell-code col-know-id" title={k.knowledge_id}>
                              <strong>{k.knowledge_id}</strong>
                            </td>
                            <td className="cell-doc-name col-know-q" title={k.question}>
                              ❓ {k.question}
                            </td>
                            <td className="cell-doc-name col-know-ans" title={k.answer}>
                              💬 {k.answer}
                            </td>
                            <td className="col-know-cat col-center">
                              <span className="category-chip" title={k.knowledge_type}>{k.knowledge_type}</span>
                            </td>
                            <td className="col-know-status col-center">
                              <span className={`status-pill pill-${k.status ? k.status.toLowerCase().replace("_", "-") : "approved"}`}>
                                {k.status}
                              </span>
                            </td>
                            <td className="col-know-action col-center">
                              <button
                                className={`btn-table-action ${k.status === "approved" ? "btn-deact" : "btn-act"}`}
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
              </div>
            )}

            {/* VIEW 5: EMPLOYEE'S HR REQUESTS (Employee Role) */}
            {activeTab === "requests" && !isHR && (
              <div className="dashboard-view-container">
                <div className="dashboard-header-row">
                  <div>
                    <h2 className="dashboard-title">📋 My Support Requests ({reqList.length})</h2>
                    <p className="dashboard-desc">
                      Track questions escalated to HR. When HR resolves your inquiry, the verified answer will appear here.
                    </p>
                  </div>
                </div>

                {reqList.length === 0 ? (
                  <div className="dashboard-empty-card">
                    <p>You haven't submitted any HR tickets yet. If the chatbot cannot find an answer, click 'Ask HR'.</p>
                  </div>
                ) : (
                  <div className="cortex-cards-list">
                    {reqList.map((req) => (
                      <div key={req.request_id} className="ticket-detail-card">
                        <div className="ticket-top-row">
                          <div className="ticket-meta-left">
                            <span className="ticket-id-tag">Ticket #{String(req.request_id).replace(/^REQ-/, "").replace(/^#/, "")}</span>
                            <span className="ticket-date-tag">{new Date(req.created_at).toLocaleString()}</span>
                          </div>
                          <span className={`status-pill pill-${req.status ? req.status.toLowerCase().replace(" ", "-") : "pending"}`}>
                            {req.status}
                          </span>
                        </div>

                        <div className="ticket-content">
                          <p className="ticket-question-text">
                            <strong>Your Question:</strong> {req.question}
                          </p>

                          {req.status === "Resolved" && req.hr_response ? (
                            <div className="ticket-answer-highlight">
                              <strong>💬 Official HR Response:</strong>
                              <p>{req.hr_response}</p>
                              {req.resolved_at && (
                                <span className="resolved-timestamp">
                                  Resolved on: {new Date(req.resolved_at).toLocaleString()}
                                </span>
                              )}
                            </div>
                          ) : req.status === "In Progress" ? (
                            <div className="ticket-status-note note-progress">
                              ⏳ HR is actively investigating your inquiry.
                            </div>
                          ) : (
                            <div className="ticket-status-note note-pending">
                              🕒 Your request is queued for HR review.
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* VIEW 6: EMPLOYEE'S COMPANY POLICIES (Employee Role) */}
            {activeTab === "policies" && !isHR && (
              <div className="dashboard-view-container">
                <div className="dashboard-header-row">
                  <div>
                    <h2 className="dashboard-title">📄 Company Policies Directory</h2>
                    <p className="dashboard-desc">
                      Browse all officially published and active UCC Environmental HR policy documents. Click any policy to view or download.
                    </p>
                  </div>
                </div>

                {docList.filter((d) => d && d.status === "active").length === 0 ? (
                  <div className="dashboard-empty-card">
                    <p>No active policy documents published yet.</p>
                  </div>
                ) : (
                  <div className="cortex-table-card">
                    <table className="cortex-table table-policies">
                      <thead>
                        <tr>
                          <th className="col-pol-name">Policy Document</th>
                          <th className="col-pol-ver col-center">Version</th>
                          <th className="col-pol-chunks">Indexed Sections</th>
                          <th className="col-pol-date">Effective Date</th>
                          <th className="col-pol-status col-center">Status</th>
                          <th className="col-pol-action col-center">Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {docList
                          .filter((d) => d && d.status === "active")
                          .map((doc) => (
                            <tr key={doc.document_id}>
                              <td className="cell-doc-name col-pol-name" title={`Click to download ${doc.document_name}`}>
                                <button
                                  className="btn-doc-link"
                                  onClick={() => downloadDocument(doc)}
                                  title={`Download ${doc.document_name}`}
                                >
                                  📄 {doc.document_name}
                                </button>
                              </td>
                              <td className="col-pol-ver col-center">v{doc.version}</td>
                              <td className="col-pol-chunks">{doc.number_of_chunks} chunks</td>
                              <td className="col-pol-date">{new Date(doc.uploaded_at).toLocaleDateString()}</td>
                              <td className="col-pol-status col-center">
                                <span className="status-pill pill-active">Active Policy</span>
                              </td>
                              <td className="col-pol-action col-center">
                                <button
                                  className="btn-table-action btn-download"
                                  onClick={() => downloadDocument(doc)}
                                  title={`Download ${doc.document_name}`}
                                >
                                  📥 Download
                                </button>
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </main>
      </div>

      {/* CITATION HIGHLIGHT & LIVE PDF VIEWER WINDOW POPUP */}
      {selectedCitation && (
        <div
          className="cortex-modal-overlay citation-modal-overlay"
          onClick={() => setSelectedCitation(null)}
        >
          <div
            className="cortex-modal-box citation-viewer-modal"
            onClick={(e) => e.stopPropagation()}
          >
            {/* 1. MODAL HEADER */}
            <div className="citation-modal-header">
              <div className="citation-header-left">
                <div className="citation-title-row">
                  <span className="citation-header-icon">
                    {selectedCitation.type === "hr_knowledge" ? "👤" : "📄"}
                  </span>
                  <h3 className="citation-header-title">
                    {selectedCitation.document_name || selectedCitation.question || "Policy Citation"}
                  </h3>
                </div>

                <div className="citation-meta-pills">
                  {selectedCitation.page && (
                    <span className="citation-tag tag-page">📍 Page {selectedCitation.page}</span>
                  )}
                  {selectedCitation.version && (
                    <span className="citation-tag tag-ver">v{selectedCitation.version}</span>
                  )}
                  <span className="citation-tag tag-verified">
                    {selectedCitation.type === "hr_knowledge"
                      ? "👤 HR Approved Knowledge"
                      : "🛡️ Grounded Policy Document"}
                  </span>
                </div>
              </div>

              <div className="citation-header-actions">
                {selectedCitation.document_id && (
                  <>
                    <button
                      className="btn-citation-action btn-cite-popout"
                      onClick={() => {
                        const page = selectedCitation.page || 1;
                        window.open(
                          `${API_BASE}/documents/${selectedCitation.document_id}/download?token=${token}&inline=true#page=${page}`,
                          "_blank",
                          "width=1180,height=900,resizable=yes,scrollbars=yes"
                        );
                      }}
                      title="Open full PDF in detached browser window"
                    >
                      ⤢ Open in Browser Window
                    </button>
                    <button
                      className="btn-citation-action btn-cite-download"
                      onClick={() => downloadDocument(selectedCitation)}
                      title="Download PDF file"
                    >
                      📥 Download PDF
                    </button>
                  </>
                )}
                <button
                  className="btn-modal-close"
                  onClick={() => setSelectedCitation(null)}
                  title="Close (Esc)"
                >
                  ✕
                </button>
              </div>
            </div>

            {/* MODAL BODY: NATIVE PDF CANVAS VIEWER WITH SENTENCE YELLOW HIGHLIGHTS */}
            <div className="citation-modal-body">
              {selectedCitation.document_id ? (
                <PdfHighlightViewer
                  documentId={selectedCitation.document_id}
                  documentName={selectedCitation.document_name}
                  initialPage={Number(selectedCitation.page) || 1}
                  excerpt={selectedCitation.excerpt || ""}
                  answer={selectedCitation.answer || ""}
                  query={responseObj ? responseObj.query : ""}
                  token={token}
                  apiBase={API_BASE}
                />
              ) : (
                <div className="citation-knowledge-card">
                  <div className="citation-card-header">
                    <span className="citation-header-icon">👤</span>
                    <strong>{selectedCitation.title || "HR Approved Knowledge"}</strong>
                  </div>
                  <h4 className="citation-knowledge-q">{selectedCitation.question}</h4>
                  <p className="citation-knowledge-ans">
                    {selectedCitation.excerpt || selectedCitation.answer || "Official answer approved by HR."}
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <MainApp />
    </ErrorBoundary>
  );
}
