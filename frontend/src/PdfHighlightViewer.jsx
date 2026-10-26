import React, { useState, useEffect, useRef, useCallback } from "react";

// Helper: Extract top evidence sentences from excerpt matching answer/query
function getTargetHighlightSentences(excerpt, answer, query) {
  if (!excerpt) return [];

  const rawSentences = excerpt
    .split(/(?<=[.!?])\s+|\n+|(?<=[;])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 8);

  if (rawSentences.length <= 2) {
    return rawSentences;
  }

  const searchWords = `${query || ""} ${answer || ""}`
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 3);

  const stopWords = new Set([
    "this", "that", "with", "from", "have", "been", "were", "they", "will", "would",
    "their", "about", "which", "official", "policy", "document", "based", "according",
    "employee", "employees", "please", "refer", "pages", "page"
  ]);

  const meaningfulWords = searchWords.filter((w) => !stopWords.has(w));

  const scored = rawSentences.map((s) => {
    const sLower = s.toLowerCase();
    let score = 0;
    for (const w of meaningfulWords) {
      if (sLower.includes(w)) score += 1;
    }
    return { sentence: s, score };
  });

  scored.sort((a, b) => b.score - a.score);

  const topMatches = scored.filter((item) => item.score > 0).slice(0, 2);
  if (topMatches.length > 0) {
    return topMatches.map((m) => m.sentence);
  }

  return rawSentences.slice(0, 2);
}

// Ensure PDF.js is loaded from CDN
function ensurePdfJsLoaded() {
  if (window.pdfjsLib) {
    if (!window.pdfjsLib.GlobalWorkerOptions.workerSrc) {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc =
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
    }
    return Promise.resolve(window.pdfjsLib);
  }

  return new Promise((resolve, reject) => {
    const existing = document.getElementById("pdfjs-cdn-script");
    if (existing) {
      existing.addEventListener("load", () => {
        window.pdfjsLib.GlobalWorkerOptions.workerSrc =
          "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
        resolve(window.pdfjsLib);
      });
      existing.addEventListener("error", reject);
      return;
    }

    const script = document.createElement("script");
    script.id = "pdfjs-cdn-script";
    script.src = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
    script.onload = () => {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc =
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
      resolve(window.pdfjsLib);
    };
    script.onerror = () => reject(new Error("Failed to load PDF.js from CDN"));
    document.head.appendChild(script);
  });
}

export default function PdfHighlightViewer({
  documentId,
  documentName,
  initialPage = 1,
  excerpt = "",
  answer = "",
  query = "",
  token = "",
  apiBase = "",
}) {
  const [pdfDoc, setPdfDoc] = useState(null);
  const [currentPage, setCurrentPage] = useState(initialPage || 1);
  const [totalPages, setTotalPages] = useState(1);
  const [zoomScale, setZoomScale] = useState(1.25);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState("");
  const [highlights, setHighlights] = useState([]);

  const canvasRef = useRef(null);
  const scrollContainerRef = useRef(null);
  const renderTaskRef = useRef(null);

  const targetPageNumber = initialPage || 1;

  // 1. Load PDF Document via ArrayBuffer
  useEffect(() => {
    let isCancelled = false;

    async function loadDocument() {
      if (!documentId) return;
      setLoading(true);
      setErrorMsg("");

      try {
        await ensurePdfJsLoaded();

        const url = `${apiBase}/documents/${documentId}/download?token=${token}&inline=true`;
        const res = await fetch(url);
        if (!res.ok) {
          throw new Error(`Server returned HTTP ${res.status} when fetching PDF.`);
        }
        const data = await res.arrayBuffer();

        if (isCancelled) return;

        const loadedPdf = await window.pdfjsLib.getDocument({ data }).promise;

        if (isCancelled) return;

        setPdfDoc(loadedPdf);
        setTotalPages(loadedPdf.numPages);
        setCurrentPage(Math.min(Math.max(1, targetPageNumber), loadedPdf.numPages));
        setLoading(false);
      } catch (err) {
        if (!isCancelled) {
          console.error("PDF.js load error:", err);
          setErrorMsg(err.message || "Failed to load PDF document.");
          setLoading(false);
        }
      }
    }

    loadDocument();

    return () => {
      isCancelled = true;
    };
  }, [documentId, apiBase, token, targetPageNumber]);

  // 2. Render Page Canvas and Compute Precise Yellow Highlight Rectangles
  const renderPage = useCallback(async () => {
    if (!pdfDoc || !canvasRef.current) return;

    if (renderTaskRef.current) {
      try {
        renderTaskRef.current.cancel();
      } catch {
        // Render task was already completed or cancelled
      }
    }

    try {
      const page = await pdfDoc.getPage(currentPage);
      const canvas = canvasRef.current;
      if (!canvas) return;

      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;

      // Calculate viewport at high resolution
      const viewport = page.getViewport({ scale: zoomScale * dpr });
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      canvas.style.width = `${viewport.width / dpr}px`;
      canvas.style.height = `${viewport.height / dpr}px`;

      const renderContext = {
        canvasContext: ctx,
        viewport,
      };

      renderTaskRef.current = page.render(renderContext);
      await renderTaskRef.current.promise;

      // Only compute and display highlights if this is the cited target page
      if (currentPage === targetPageNumber && excerpt) {
        const textContent = await page.getTextContent();
        const targetSentences = getTargetHighlightSentences(excerpt, answer, query);

        // Normalize target sentences into n-grams and substantive words
        const targetWords = [];
        const targetBigrams = new Set();
        for (const s of targetSentences) {
          const words = s
            .toLowerCase()
            .replace(/[^a-z0-9\s]/g, " ")
            .split(/\s+/)
            .filter((w) => w.length >= 2);
          targetWords.push(...words);
          for (let i = 0; i < words.length - 1; i++) {
            targetBigrams.add(`${words[i]} ${words[i + 1]}`);
          }
        }

        const targetWordsSet = new Set(targetWords);
        const computedBoxes = [];

        for (const item of textContent.items) {
          const itemStr = item.str || "";
          const itemWords = itemStr
            .toLowerCase()
            .replace(/[^a-z0-9\s]/g, " ")
            .split(/\s+/)
            .filter((w) => w.length >= 2);

          if (itemWords.length === 0) continue;

          let isMatch = false;

          // Check bigram match
          const itemJoined = itemWords.join(" ");
          for (const bg of targetBigrams) {
            if (itemJoined.includes(bg)) {
              isMatch = true;
              break;
            }
          }

          // Check substantive word ratio
          if (!isMatch) {
            const overlap = itemWords.filter((w) => targetWordsSet.has(w)).length;
            if (overlap >= 2 && overlap / itemWords.length >= 0.5) {
              isMatch = true;
            } else if (itemWords.length === 1 && overlap === 1 && itemWords[0].length >= 4) {
              // Exact single key word match within the sentence
              const fullTargetText = targetSentences.join(" ").toLowerCase();
              if (fullTargetText.includes(itemWords[0])) {
                isMatch = true;
              }
            }
          }

          if (isMatch) {
            const tx = item.transform[4];
            const ty = item.transform[5];
            const fontHeight = Math.abs(item.transform[3]) || item.height || 12;
            const itemWidth = item.width || (fontHeight * itemStr.length * 0.5);

            // Convert PDF coordinates to viewport coordinates
            const rect = viewport.convertToViewportRectangle([
              tx - 1,
              ty - fontHeight * 0.18,
              tx + itemWidth + 2,
              ty + fontHeight * 0.88,
            ]);

            const left = Math.min(rect[0], rect[2]) / dpr;
            const top = Math.min(rect[1], rect[3]) / dpr;
            const width = Math.abs(rect[2] - rect[0]) / dpr;
            const height = Math.abs(rect[3] - rect[1]) / dpr;

            computedBoxes.push({ left, top, width, height });
          }
        }

        setHighlights(computedBoxes);

        // Auto-scroll container to center the first highlight box
        if (computedBoxes.length > 0 && scrollContainerRef.current) {
          setTimeout(() => {
            if (scrollContainerRef.current) {
              const targetTop = Math.max(0, computedBoxes[0].top - 100);
              scrollContainerRef.current.scrollTo({
                top: targetTop,
                behavior: "smooth",
              });
            }
          }, 150);
        }
      } else {
        setHighlights([]);
      }
    } catch (err) {
      if (err?.name !== "RenderingCancelledException") {
        console.error("PDF page render error:", err);
      }
    }
  }, [pdfDoc, currentPage, zoomScale, targetPageNumber, excerpt, answer, query]);

  useEffect(() => {
    renderPage();
  }, [renderPage]);

  // Page navigation handlers
  const handlePrevPage = () => {
    if (currentPage > 1) setCurrentPage((p) => p - 1);
  };

  const handleNextPage = () => {
    if (currentPage < totalPages) setCurrentPage((p) => p + 1);
  };

  const handleJumpToTarget = () => {
    setCurrentPage(targetPageNumber);
  };

  // Zoom handlers
  const handleZoomIn = () => {
    setZoomScale((z) => Math.min(2.0, Number((z + 0.2).toFixed(2))));
  };

  const handleZoomOut = () => {
    setZoomScale((z) => Math.max(0.75, Number((z - 0.2).toFixed(2))));
  };

  const handleResetZoom = () => {
    setZoomScale(1.25);
  };

  if (loading) {
    return (
      <div className="pdf-native-loading-card">
        <div className="pdf-spinner"></div>
        <p>Loading official policy PDF and locating page {targetPageNumber}...</p>
      </div>
    );
  }

  if (errorMsg) {
    return (
      <div className="pdf-native-error-card">
        <p>⚠️ {errorMsg}</p>
        <p className="pdf-error-sub">You can still view the document directly:</p>
        <div className="pdf-error-actions">
          <a
            href={`${apiBase}/documents/${documentId}/download?token=${token}&inline=true#page=${targetPageNumber}`}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-pdf-fallback"
          >
            Open in Browser Window ↗
          </a>
        </div>
      </div>
    );
  }

  return (
    <div className="pdf-native-viewer-root">
      {/* PROFESSIONAL PDF TOOLBAR */}
      <div className="pdf-native-toolbar">
        {/* PAGE NAVIGATION */}
        <div className="pdf-tool-group">
          <button
            type="button"
            className="pdf-tool-btn"
            onClick={handlePrevPage}
            disabled={currentPage <= 1}
            title="Previous Page"
          >
            ◀
          </button>

          <span className="pdf-page-indicator">
            Page <strong>{currentPage}</strong> of <strong>{totalPages}</strong>
          </span>

          <button
            type="button"
            className="pdf-tool-btn"
            onClick={handleNextPage}
            disabled={currentPage >= totalPages}
            title="Next Page"
          >
            ▶
          </button>

          {currentPage !== targetPageNumber && (
            <button
              type="button"
              className="pdf-tool-btn btn-jump-citation"
              onClick={handleJumpToTarget}
              title={`Return to cited Page ${targetPageNumber}`}
            >
              📍 Go to Cited Page {targetPageNumber}
            </button>
          )}

          {currentPage === targetPageNumber && highlights.length > 0 && (
            <span className="pdf-badge-highlighted">
              ✨ {highlights.length} highlighted evidence line{highlights.length > 1 ? "s" : ""} on this page
            </span>
          )}
        </div>

        {/* ZOOM CONTROLS */}
        <div className="pdf-tool-group">
          <button
            type="button"
            className="pdf-tool-btn"
            onClick={handleZoomOut}
            disabled={zoomScale <= 0.75}
            title="Zoom Out"
          >
            −
          </button>
          <span className="pdf-zoom-label" onClick={handleResetZoom} title="Click to reset zoom (125%)">
            {Math.round(zoomScale * 100)}%
          </span>
          <button
            type="button"
            className="pdf-tool-btn"
            onClick={handleZoomIn}
            disabled={zoomScale >= 2.0}
            title="Zoom In"
          >
            +
          </button>
          <button
            type="button"
            className="pdf-tool-btn btn-zoom-fit"
            onClick={handleResetZoom}
            title="Reset Zoom to 125%"
          >
            Reset
          </button>
        </div>
      </div>

      {/* CANVAS CONTAINER WITH YELLOW HIGHLIGHT OVERLAY */}
      <div className="pdf-native-scroll-area" ref={scrollContainerRef}>
        <div className="pdf-native-page-canvas-wrapper">
          <canvas ref={canvasRef} className="pdf-native-canvas" />

          {/* YELLOW HIGHLIGHT BOXES OVER THE SENTENCE */}
          {highlights.map((box, idx) => (
            <div
              key={idx}
              className="pdf-canvas-highlight-box"
              style={{
                left: `${box.left}px`,
                top: `${box.top}px`,
                width: `${box.width}px`,
                height: `${box.height}px`,
              }}
              title="Corroborating policy evidence for your question"
            />
          ))}
        </div>
      </div>
    </div>
  );
}
