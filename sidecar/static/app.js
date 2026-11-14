/**
 * Adam WebUI Sidecar - Client Application
 * Polished, Coherent, Responsive Assistant Interface
 * Unified ReAct turns, explicit Start & Stop controls, and canonical history.
 */

(function () {
  "use strict";

  // DOM Elements - Navigation & Header
  const mobileNav = document.getElementById("mobileNav");
  const mobileTabChat = document.getElementById("mobileTabChat");
  const mobileTabSidebar = document.getElementById("mobileTabSidebar");
  const mainLayout = document.getElementById("mainLayout");
  const chatSection = document.getElementById("chatSection");
  const sidebarSection = document.getElementById("sidebarSection");

  const connBadge = document.getElementById("connBadge");
  const connText = document.getElementById("connText");
  const stateBadge = document.getElementById("stateBadge");
  const stateText = document.getElementById("stateText");
  const modelBadge = document.getElementById("modelBadge");
  const modelText = document.getElementById("modelText");
  const headerMeetingBadge = document.getElementById("headerMeetingBadge");
  const headerMeetingText = document.getElementById("headerMeetingText");
  const ttsBadge = document.getElementById("ttsBadge");
  const ttsText = document.getElementById("ttsText");
  const authBadge = document.getElementById("authBadge");
  const authText = document.getElementById("authText");
  const hostText = document.getElementById("hostText");

  // DOM Elements - Conversation & Messages
  const chatMessages = document.getElementById("chatMessages");
  const scrollToBottomBtn = document.getElementById("scrollToBottomBtn");
  const clearChatBtn = document.getElementById("clearChatBtn");

  // DOM Elements - Active Run Control Center
  const runBanner = document.getElementById("runBanner");
  const runStateBadge = document.getElementById("runStateBadge");
  const runStateText = document.getElementById("runStateText");
  const runIdText = document.getElementById("runIdText");
  const runTimerText = document.getElementById("runTimerText");
  const runProgressText = document.getElementById("runProgressText");
  const cancelChatBtn = document.getElementById("cancelChatBtn");
  const cancelBtnText = document.getElementById("cancelBtnText");

  // Legacy status bar (kept for backward compatibility)
  const statusBar = document.getElementById("statusBar");
  const statusMessage = document.getElementById("statusMessage");

  // DOM Elements - Task Composer
  const chatForm = document.getElementById("chatForm");
  const chatInput = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const composerStopBtn = document.getElementById("composerStopBtn");

  // DOM Elements - Sidebar & Controls
  const meetingStartBtn = document.getElementById("meetingStartBtn");
  const meetingStopBtn = document.getElementById("meetingStopBtn");
  const meetingModeState = document.getElementById("meetingModeState");
  const toolActivity = document.getElementById("toolActivity");
  const toolActivityEmpty = document.getElementById("toolActivityEmpty");

  const telemetryMode = document.getElementById("telemetryMode");
  const telemetryModel = document.getElementById("telemetryModel");
  const telemetryTools = document.getElementById("telemetryTools");
  const telemetryTts = document.getElementById("telemetryTts");

  // DOM Elements - Auth Modal
  const authModal = document.getElementById("authModal");
  const closeAuthModalBtn = document.getElementById("closeAuthModalBtn");
  const tokenInput = document.getElementById("tokenInput");
  const toggleTokenVisibilityBtn = document.getElementById("toggleTokenVisibilityBtn");
  const authModalStatus = document.getElementById("authModalStatus");
  const clearTokenBtn = document.getElementById("clearTokenBtn");
  const saveTokenBtn = document.getElementById("saveTokenBtn");

  // =========================================================================
  // Application State
  // =========================================================================

  let ws = null;
  let wsGeneration = 0;
  let wsConnecting = false;
  let reconnectTimer = null;
  let heartbeatTimer = null;
  let loadedRevision = null;

  // Task Run state: "ready" | "starting" | "working" | "waiting on confirmation" | "stopping" | "completed" | "cancelled" | "failed"
  let currentTaskState = "ready";
  let activeRequestId = null;
  let activeRequestTransmitted = false;
  let activeChatRow = null;
  let activeRunTools = [];
  let isSending = false;
  let chatReady = false;
  let chatStatusVerified = false;
  let chatHistoryVerified = false;

  // Timer & progress tracking
  let taskStartedAt = null;
  let taskElapsedInterval = null;
  let taskProgressMessage = "";

  // Chat rows tracked per WebSocket connection
  const chatRowsBySocket = new Map();
  const liveTools = new Map();

  // Pending queue for offline send
  let pendingChatMessage = null;
  let pendingChatRow = null;
  let pendingChatRequestId = null;
  let pendingChatTimeout = null;
  let composerRevision = 0;

  // History sync & snapshot
  let historyLoaded = false;
  let historyLoading = false;
  let historyLoadPromise = null;
  let historySnapshot = null;
  let historyGeneration = 0;
  let historyReloadPending = false;
  let historyUserMessageCounts = new Map();

  // =========================================================================
  // Auth Token Utilities
  // =========================================================================

  function getStoredToken() {
    return localStorage.getItem("adam_webui_auth_token") || "";
  }

  function setStoredToken(token) {
    if (token) {
      localStorage.setItem("adam_webui_auth_token", token);
    } else {
      localStorage.removeItem("adam_webui_auth_token");
    }
  }

  function getAuthHeaders() {
    const token = getStoredToken();
    const headers = { "Content-Type": "application/json" };
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    return headers;
  }

  // =========================================================================
  // Helpers & Formatting
  // =========================================================================

  function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function formatTime(isoStr) {
    if (!isoStr) {
      const now = new Date();
      return now.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
    }
    try {
      const d = new Date(isoStr);
      if (isNaN(d.getTime())) return "Time unavailable";
      return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
    } catch {
      return "Time unavailable";
    }
  }

  function formatDuration(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, "0")}`;
  }

  function copyToClipboard(text, triggerBtn) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(() => {
      const originalText = triggerBtn.innerHTML;
      triggerBtn.innerHTML = `
        <svg viewBox="0 0 16 16" fill="currentColor" width="12" height="12" aria-hidden="true">
          <path d="M13.854 3.646a.5.5 0 0 1 0 .708l-7 7a.5.5 0 0 1-.708 0l-3.5-3.5a.5.5 0 1 1 .708-.708L6.5 10.293l6.646-6.647a.5.5 0 0 1 .708 0z"/>
        </svg>
        <span>Copied</span>
      `;
      setTimeout(() => {
        triggerBtn.innerHTML = originalText;
      }, 1600);
    }).catch((err) => {
      console.warn("Could not copy to clipboard:", err);
    });
  }

  // =========================================================================
  // Complete Multiline Markdown Rendering
  // =========================================================================

  function renderFormattedMessage(rawText) {
    if (!rawText) return "";
    const escaped = escapeHtml(rawText);

    // Extract code blocks first to protect code content
    const codeBlocks = [];
    let processed = escaped.replace(/```([a-zA-Z0-9_-]*)[^\S\r\n]*\r?\n([\s\S]*?)```/g, (match, lang, code) => {
      const id = codeBlocks.length;
      codeBlocks.push({ lang: lang.trim(), code });
      return `\n\n@@CODE_BLOCK_${id}@@\n\n`;
    });

    // Extract markdown tables
    processed = processed.replace(/(?:^\|.+?\|[^\S\r\n]*(?:\r?\n|$)){2,}/gm, (tableMatch) => {
      const lines = tableMatch.trim().split(/\r?\n/).filter(Boolean);
      if (lines.length < 2) return tableMatch;

      const parseCells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const headerCells = parseCells(lines[0]);
      const sep = lines[1];
      if (!sep.includes("-")) return tableMatch;

      const bodyRows = lines.slice(2).map(parseCells);
      let tableHtml = '<div class="table-container"><table class="markdown-table"><thead><tr>';
      headerCells.forEach((h) => {
        tableHtml += `<th>${h}</th>`;
      });
      tableHtml += "</tr></thead><tbody>";
      bodyRows.forEach((row) => {
        tableHtml += "<tr>";
        row.forEach((cell) => {
          tableHtml += `<td>${cell}</td>`;
        });
        tableHtml += "</tr>";
      });
      tableHtml += "</tbody></table></div>";
      return `\n\n${tableHtml}\n\n`;
    });

    // Inline code
    processed = processed.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');

    // Bold & Italics
    processed = processed.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    processed = processed.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    // Markdown Links: [text](https://...)
    processed = processed.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" class="msg-link" target="_blank" rel="noopener noreferrer">$1</a>'
    );

    // Blockquotes (lines starting with &gt; )
    processed = processed.replace(/^&gt;\s+(.*)$/gm, "\n\n<blockquote>$1</blockquote>\n\n");

    // Bulleted lists (lines starting with - or *)
    processed = processed.replace(/^[-*]\s+(.*)$/gm, "<!--ul--><li>$1</li>");
    processed = processed.replace(/(?:<!--ul--><li>.*<\/li>(?:\n|$))+/g, (match) => {
      const items = match.replace(/<!--ul-->/g, "").trimEnd();
      return `\n\n<ul class="msg-list">\n${items}\n</ul>\n\n`;
    });

    // Numbered lists (lines starting with 1. )
    processed = processed.replace(/^\d+\.\s+(.*)$/gm, "<!--ol--><li>$1</li>");
    processed = processed.replace(/(?:<!--ol--><li>.*<\/li>(?:\n|$))+/g, (match) => {
      const items = match.replace(/<!--ol-->/g, "").trimEnd();
      return `\n\n<ol class="msg-list">\n${items}\n</ol>\n\n`;
    });

    // Paragraphs and breaks: render every line and paragraph in full
    const blocks = processed.split(/\n{2,}/);
    processed = blocks
      .map((block) => {
        const trimmed = block.trim();
        if (!trimmed) return "";
        if (
          trimmed.startsWith("@@CODE_BLOCK_") ||
          trimmed.startsWith("<pre>") ||
          trimmed.startsWith("<ul>") ||
          trimmed.startsWith("<ul class=\"msg-list\">") ||
          trimmed.startsWith("<ol>") ||
          trimmed.startsWith("<ol class=\"msg-list\">") ||
          trimmed.startsWith("<blockquote>") ||
          trimmed.startsWith("<div class=\"table-container\"") ||
          trimmed.startsWith("<table")
        ) {
          return trimmed;
        }
        return `<p>${trimmed.replace(/\n/g, "<br>")}</p>`;
      })
      .filter(Boolean)
      .join("");

    // Re-insert code blocks with copy button
    processed = processed.replace(/@@CODE_BLOCK_(\d+)@@/g, (match, idx) => {
      const block = codeBlocks[Number(idx)];
      if (!block) return "";
      const langName = block.lang || "text";
      return `<div class="code-block-wrapper">
        <div class="code-block-header">
          <span class="code-lang-tag">${escapeHtml(langName)}</span>
          <button type="button" class="btn-copy-code" title="Copy code snippet" aria-label="Copy code">
            <svg viewBox="0 0 16 16" fill="currentColor" width="12" height="12" aria-hidden="true">
              <path d="M4 1.5H3a2 2 0 0 0-2 2V14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V3.5a2 2 0 0 0-2-2h-1v1h1a1 1 0 0 1 1 1V14a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V3.5a1 1 0 0 1 1-1h1v-1z"/>
              <path d="M9.5 1a.5.5 0 0 1 .5.5v1a.5.5 0 0 1-.5.5h-3a.5.5 0 0 1-.5-.5v-1a.5.5 0 0 1 .5-.5h3zm-3-1A1.5 1.5 0 0 0 5 1.5v1A1.5 1.5 0 0 0 6.5 4h3A1.5 1.5 0 0 0 11 2.5v-1A1.5 1.5 0 0 0 9.5 0h-3z"/>
            </svg>
            <span>Copy</span>
          </button>
        </div>
        <pre><code class="code-content">${block.code}</code></pre>
      </div>`;
    });

    return processed;
  }

  // =========================================================================
  // Scroll Detection & Auto-Scroll
  // =========================================================================

  function isUserScrolledNearBottom() {
    if (!chatMessages) return true;
    const threshold = 120;
    const pos = chatMessages.scrollTop + chatMessages.clientHeight;
    return chatMessages.scrollHeight - pos <= threshold;
  }

  function updateScrollButton() {
    if (!scrollToBottomBtn || !chatMessages) return;
    if (isUserScrolledNearBottom()) {
      scrollToBottomBtn.classList.add("hidden");
    } else {
      scrollToBottomBtn.classList.remove("hidden");
    }
  }

  if (chatMessages) {
    chatMessages.addEventListener("scroll", updateScrollButton, { passive: true });
  }

  if (scrollToBottomBtn) {
    scrollToBottomBtn.addEventListener("click", () => {
      if (chatMessages) {
        chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: "smooth" });
        scrollToBottomBtn.classList.add("hidden");
      }
    });
  }

  // Delegate click for code snippet copy
  document.addEventListener("click", (e) => {
    const copyCodeBtn = e.target.closest(".btn-copy-code");
    if (copyCodeBtn) {
      const wrapper = copyCodeBtn.closest(".code-block-wrapper");
      if (wrapper) {
        const codeEl = wrapper.querySelector("code");
        if (codeEl) {
          copyToClipboard(codeEl.textContent, copyCodeBtn);
        }
      }
    }
  });

  // =========================================================================
  // Message Rendering in Conversation Stream
  // =========================================================================

  function appendMessage(role, content, toolCalls, timestamp, options = {}) {
    if (!chatMessages) return null;
    const wasNearBottom = isUserScrolledNearBottom();
    const row = document.createElement("div");
    row.className = `message-row message-${role}`;

    if (options.preserveOnHistoryRefresh) row.dataset.preserveOnHistoryRefresh = "true";
    if (options.outcomeUnknownFor) row.dataset.outcomeUnknownFor = options.outcomeUnknownFor;
    if (options.requestId) row.dataset.chatRequestId = options.requestId;

    const header = document.createElement("div");
    header.className = "message-header";

    const avatarInline = document.createElement("span");
    avatarInline.className = `message-avatar-inline avatar-${role}`;
    avatarInline.setAttribute("aria-hidden", "true");

    if (role === "assistant") {
      avatarInline.innerHTML = `
        <svg viewBox="0 0 32 32" fill="none" class="avatar-svg">
          <rect x="4" y="4" width="24" height="24" rx="6" stroke="currentColor" stroke-width="2"/>
          <path d="M10 21L16 9L22 21M12 17H20" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
        </svg>
      `;
    } else {
      avatarInline.innerHTML = `
        <svg viewBox="0 0 16 16" fill="currentColor" class="avatar-svg">
          <path d="M8 8a3 3 0 1 0 0-6 3 3 0 0 0 0 6zm2-3a2 2 0 1 1-4 0 2 2 0 0 1 4 0zm4 8c0 1-1 1-1 1H3s-1 0-1-1 1-4 6-4 6 3 6 4zm-1-.004c-.001-.246-.154-.986-.832-1.664C11.516 10.68 10.289 10 8 10c-2.29 0-3.516.68-4.168 1.332-.678.678-.83 1.418-.832 1.664h10z"/>
        </svg>
      `;
    }

    const author = document.createElement("span");
    author.className = "message-author";
    author.textContent = role === "user" ? "You" : "Adam";

    const time = document.createElement("span");
    time.className = "message-time";
    if (options.timestampUnavailable) {
      time.textContent = "Time unavailable";
      time.title = "No source timestamp is available for this history message.";
    } else {
      time.textContent = formatTime(timestamp);
    }

    header.appendChild(avatarInline);
    header.appendChild(author);
    header.appendChild(time);
    row.appendChild(header);

    if (content) {
      const body = document.createElement("div");
      body.className = "message-body";
      if (role === "assistant") {
        body.innerHTML = renderFormattedMessage(content);
      } else {
        body.textContent = content; // User text preserves whitespace via CSS white-space: pre-wrap
      }
      row.appendChild(body);

      // Assistant action bar (Copy button)
      if (role === "assistant") {
        const actions = document.createElement("div");
        actions.className = "message-actions";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn-msg-action";
        copyBtn.title = "Copy message text";
        copyBtn.setAttribute("aria-label", "Copy message text");
        copyBtn.innerHTML = `
          <svg viewBox="0 0 16 16" fill="currentColor" width="12" height="12" aria-hidden="true">
            <path d="M4 1.5H3a2 2 0 0 0-2 2V14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V3.5a2 2 0 0 0-2-2h-1v1h1a1 1 0 0 1 1 1V14a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V3.5a1 1 0 0 1 1-1h1v-1z"/>
            <path d="M9.5 1a.5.5 0 0 1 .5.5v1a.5.5 0 0 1-.5.5h-3a.5.5 0 0 1-.5-.5v-1a.5.5 0 0 1 .5-.5h3zm-3-1A1.5 1.5 0 0 0 5 1.5v1A1.5 1.5 0 0 0 6.5 4h3A1.5 1.5 0 0 0 11 2.5v-1A1.5 1.5 0 0 0 9.5 0h-3z"/>
          </svg>
          <span>Copy</span>
        `;
        copyBtn.addEventListener("click", () => copyToClipboard(content, copyBtn));
        actions.appendChild(copyBtn);
        row.appendChild(actions);
      }
    }

    // Tool call badges attached cleanly under assistant messages
    if (toolCalls && toolCalls.length > 0) {
      const toolContainer = document.createElement("div");
      toolContainer.className = "tool-calls-container";
      toolCalls.forEach((tc) => {
        let toolName = tc;
        if (typeof tc === "object" && tc !== null) {
          toolName = tc.function?.name || tc.name || JSON.stringify(tc);
        }
        const badge = document.createElement("span");
        badge.className = "tool-badge";
        badge.innerHTML = `<span class="tool-bolt" aria-hidden="true">&#9889;</span> <span>${escapeHtml(String(toolName))}</span>`;
        toolContainer.appendChild(badge);
      });
      row.appendChild(toolContainer);
    }

    chatMessages.appendChild(row);

    if (wasNearBottom || role === "user") {
      chatMessages.scrollTop = chatMessages.scrollHeight;
    } else {
      updateScrollButton();
    }
    return row;
  }

  // =========================================================================
  // Task Run State Management & Controls
  // =========================================================================

  function setTaskState(state, message = "", errorReason = "") {
    currentTaskState = state;
    if (runBanner) {
      runBanner.className = `run-banner state-${state.replace(/\s+/g, "-")}`;
    }

    if (runStateBadge && runStateText) {
      runStateBadge.className = `run-state-badge state-${state.replace(/\s+/g, "-")}`;
      runStateText.textContent = state.toUpperCase();
    }

    if (runProgressText) {
      if (message) {
        runProgressText.textContent = message;
      } else if (state === "ready") {
        runProgressText.textContent = "Adam is ready for task instructions.";
      } else if (state === "starting") {
        runProgressText.textContent = "Initiating task run...";
      } else if (state === "working") {
        runProgressText.textContent = "Adam is reasoning and executing tools...";
      } else if (state === "waiting on confirmation") {
        runProgressText.textContent = "Awaiting verbal confirmation via microphone...";
      } else if (state === "stopping") {
        runProgressText.textContent = "Stop requested. Halting active task...";
      } else if (state === "completed") {
        runProgressText.textContent = "Task run completed.";
      } else if (state === "cancelled") {
        runProgressText.textContent = "Task run stopped.";
      } else if (state === "failed") {
        runProgressText.textContent = errorReason || "Task run failed.";
      }
    }

    // Mirror to legacy status bar
    if (statusBar && statusMessage) {
      if (state === "ready" || state === "completed" || state === "cancelled") {
        statusBar.classList.add("hidden");
      } else {
        statusBar.classList.remove("hidden");
        statusMessage.textContent = runProgressText ? runProgressText.textContent : message;
      }
    }

    // Update Start & Stop control buttons
    const clientOwnsRun = Boolean(activeRequestId && isSending);
    const isRunActive = (state === "starting" || state === "working" || state === "waiting on confirmation") && clientOwnsRun;
    const isStopping = state === "stopping" && clientOwnsRun;

    if (sendBtn) {
      sendBtn.disabled = isRunActive || isStopping || !chatReady;
    }

    if (cancelChatBtn) {
      cancelChatBtn.disabled = !isRunActive;
      if (cancelBtnText) {
        cancelBtnText.textContent = isStopping ? "Stopping…" : "Stop Run";
      }
    }

    if (composerStopBtn) {
      composerStopBtn.disabled = !isRunActive;
      composerStopBtn.textContent = isStopping ? "Stopping…" : "Stop";
    }

    if (runIdText) {
      runIdText.textContent = activeRequestId ? activeRequestId : "run-idle";
    }
  }

  function startRunTimer() {
    taskStartedAt = Date.now();
    if (taskElapsedInterval) clearInterval(taskElapsedInterval);
    if (runTimerText) runTimerText.textContent = "0:00";

    taskElapsedInterval = setInterval(() => {
      if (!taskStartedAt) return;
      const elapsedSec = (Date.now() - taskStartedAt) / 1000;
      if (runTimerText) {
        runTimerText.textContent = formatDuration(elapsedSec);
      }
    }, 1000);
  }

  function stopRunTimer() {
    if (taskElapsedInterval) {
      clearInterval(taskElapsedInterval);
      taskElapsedInterval = null;
    }
    if (taskStartedAt && runTimerText) {
      const elapsedSec = ((Date.now() - taskStartedAt) / 1000).toFixed(1);
      runTimerText.textContent = `${elapsedSec}s`;
    }
    taskStartedAt = null;
  }

  // Live tool execution feed in sidebar
  function showToolActivity(data) {
    if (!toolActivity) return;
    if (toolActivityEmpty) toolActivityEmpty.remove();

    if (data.tool && !activeRunTools.includes(data.tool)) {
      activeRunTools.push(data.tool);
    }

    let row = liveTools.get(data.span_id);
    if (!row) {
      row = document.createElement("div");
      row.className = "tool-activity-item";
      row.dataset.toolName = data.tool;
      row.dataset.toolRunning = "true";
      row.innerHTML = `
        <span class="tool-name">&#9889; ${escapeHtml(data.tool)}</span>
        <span class="tool-status-tag">running…</span>
      `;
      toolActivity.prepend(row);
      liveTools.set(data.span_id, row);
    }

    if (data.phase === "finished") {
      row.dataset.toolRunning = "false";
      row.dataset.outcome = data.outcome || "ok";
      const tag = row.querySelector(".tool-status-tag");
      if (tag) {
        const ms = data.duration_ms !== undefined && data.duration_ms !== null ? ` (${data.duration_ms}ms)` : "";
        tag.textContent = `${data.outcome || "returned"}${ms}`;
      }

      // Update progress in run banner
      if (currentTaskState === "working") {
        setTaskProgressMessage(`Tool ${data.tool} finished (${data.duration_ms || 0}ms)`);
      }
    } else if (data.phase === "started") {
      if (currentTaskState === "working") {
        setTaskProgressMessage(`Executing tool: ${data.tool}…`);
      }
    }
  }

  // Handle task_progress events from WebSocket
  function showTaskProgress(data) {
    if (!isSending) return;
    const count = Number.isInteger(data.attempt) && Number.isInteger(data.max_attempts)
      ? ` (${data.attempt}/${data.max_attempts})`
      : "";

    if (data.event === "turn.started") {
      setTaskProgressMessage("Adam began the task turn…");
    } else if (data.event === "llm.request_started") {
      setTaskProgressMessage("Querying model…");
    } else if (data.event === "llm.retrying") {
      const reason = data.reason === "429" ? "rate limited" : "request failed";
      setTaskProgressMessage(`Model ${reason}; retrying${count}…`);
    } else if (data.event === "brain.tool_recovery") {
      setTaskProgressMessage(`Tool recovery hop${count}…`);
    } else if (data.event === "brain.empty_completion_recovery") {
      setTaskProgressMessage(`Empty model completion; retrying${count}…`);
    } else if (data.event === "brain.capability_recovery") {
      setTaskProgressMessage(`Re-checking available tool capabilities${count}…`);
    } else if (data.event === "brain.long_task_progress") {
      setTaskProgressMessage("Still working on the current task step…");
    }
  }

  function setTaskProgressMessage(msg) {
    taskProgressMessage = msg;
    if (runProgressText && (currentTaskState === "working" || currentTaskState === "starting")) {
      runProgressText.textContent = msg;
    }
  }

  // =========================================================================
  // Telemetry & Status Badges
  // =========================================================================

  function setConnectionStatus(connected, mode, extra) {
    if (!connBadge || !connText) return;
    if (connected && mode === "daemon") {
      connBadge.className = "status-badge status-online";
      connText.textContent = "Connected (Daemon)";
      connBadge.title = "Connected to live Adam daemon";
    } else if (connected) {
      connBadge.className = "status-badge status-online";
      connText.textContent = "Connected (Loopback)";
      connBadge.title = "Connected to loopback server";
    } else {
      connBadge.className = "status-badge status-offline";
      connText.textContent = extra || "Disconnected";
      connBadge.title = extra || "Disconnected from Adam";
    }
  }

  function setRuntimeState(state) {
    const s = state || "IDLE";
    if (stateText) stateText.textContent = s;

    if (s !== "IDLE_LISTENING") {
      chatReady = false;
    } else if (
      chatStatusVerified &&
      chatHistoryVerified &&
      ws?.readyState === WebSocket.OPEN &&
      !hasUncertainChatRows()
    ) {
      chatReady = true;
    }

    if (stateBadge) {
      if (s === "PROCESSING_REACT") {
        stateBadge.className = "status-badge state-processing";
      } else if (s === "AWAITING_CONFIRMATION") {
        stateBadge.className = "status-badge state-confirm";
      } else if (s === "ASSISTANT_SPEAKING") {
        stateBadge.className = "status-badge state-speaking";
      } else if (s === "DISCONNECTED" || s === "OFFLINE") {
        stateBadge.className = "status-badge status-offline";
      } else {
        stateBadge.className = "status-badge state-idle";
      }
    }

    // Only update WebUI task/Stop state when THIS client owns an active WebUI request ID
    if (activeRequestId && isSending) {
      if (s === "PROCESSING_REACT") {
        if (currentTaskState !== "stopping" && currentTaskState !== "waiting on confirmation") {
          setTaskState("working");
        }
      } else if (s === "AWAITING_CONFIRMATION") {
        setTaskState("waiting on confirmation", "Adam is awaiting verbal confirmation (via microphone)...");
      }
    } else {
      // This client does not own an active WebUI request.
      if (!isSending && (currentTaskState === "working" || currentTaskState === "waiting on confirmation" || currentTaskState === "starting" || currentTaskState === "stopping")) {
        setTaskState("ready");
      }
    }
  }

  function updateMeetingModeState(data) {
    const isAc = data.meeting_session_active === true;
    const isOff = data.meeting_session_active === false;
    const label = isAc ? "Active" : isOff ? "Off" : "Unknown";

    if (meetingModeState) meetingModeState.textContent = label;
    if (headerMeetingText) headerMeetingText.textContent = `Meeting: ${label}`;

    if (headerMeetingBadge) {
      headerMeetingBadge.className = isAc
        ? "status-badge badge-meeting status-online"
        : "status-badge badge-meeting";
    }
  }

  function updateTelemetry(data) {
    if (loadedRevision && data.ui_revision && loadedRevision !== data.ui_revision) {
      if (!isSending && !chatInput?.value.trim()) {
        window.location.reload();
        return;
      }
    }

    updateMeetingModeState(data);

    if (data.mode && telemetryMode) telemetryMode.textContent = data.mode;
    if (data.model) {
      if (telemetryModel) telemetryModel.textContent = data.model;
      if (modelText) modelText.textContent = data.model;
    }
    if (data.tts_engine) {
      if (telemetryTts) telemetryTts.textContent = data.tts_engine;
      if (ttsText) ttsText.textContent = `TTS: ${data.tts_engine}`;
    }
    if (data.tools_count !== undefined && telemetryTools) {
      telemetryTools.textContent = `${data.tools_count} tools available`;
    }
    if (data.host && hostText) {
      hostText.textContent = `${data.host}:${data.port || 8765}`;
    }
    if (data.system_state) {
      setRuntimeState(data.system_state);
    }
  }

  // =========================================================================
  // Auth Token API & Modal Handlers
  // =========================================================================

  async function checkAuthStatus() {
    try {
      const res = await fetch("/api/auth/status", { headers: getAuthHeaders() });
      if (res.ok) {
        const data = await res.json();
        if (!authBadge || !authText) return data;
        if (!data.auth_required) {
          authBadge.className = "status-badge badge-auth badge-auth-off";
          authText.textContent = "Auth: Off (Loopback)";
          authBadge.title = "Authentication disabled (Loopback binding)";
        } else if (data.authenticated) {
          authBadge.className = "status-badge badge-auth badge-auth-valid";
          authText.textContent = "Auth: Active";
          authBadge.title = "Session authenticated with valid Bearer token";
        } else {
          authBadge.className = "status-badge badge-auth badge-auth-required";
          authText.textContent = "Auth: Required";
          authBadge.title = "Authentication token required. Click to configure.";
        }
        return data;
      }
    } catch (err) {
      console.warn("Auth status check failed:", err);
    }
    return null;
  }

  let lastFocusedElementBeforeModal = null;

  function getModalFocusableElements(container) {
    if (!container) return [];
    return Array.from(container.querySelectorAll(
      'button:not([disabled]), input:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
    )).filter((el) => el.offsetParent !== null || el.offsetWidth > 0 || el.offsetHeight > 0);
  }

  function openAuthModal(msg) {
    if (!authModal) return;
    lastFocusedElementBeforeModal = document.activeElement;
    authModal.classList.remove("hidden");
    authModal.setAttribute("aria-hidden", "false");
    if (authBadge) authBadge.setAttribute("aria-expanded", "true");

    if (tokenInput) {
      tokenInput.value = getStoredToken();
      tokenInput.focus();
    } else {
      const focusable = getModalFocusableElements(authModal);
      if (focusable.length) focusable[0].focus();
    }

    if (authModalStatus) {
      if (msg) {
        authModalStatus.textContent = msg;
        authModalStatus.className = "auth-modal-status status-error";
        authModalStatus.classList.remove("hidden");
      } else {
        authModalStatus.classList.add("hidden");
      }
    }
  }

  function closeAuthModal() {
    if (!authModal || authModal.classList.contains("hidden")) return;
    authModal.classList.add("hidden");
    authModal.setAttribute("aria-hidden", "true");
    if (authBadge) authBadge.setAttribute("aria-expanded", "false");

    // Restore keyboard focus
    if (lastFocusedElementBeforeModal && typeof lastFocusedElementBeforeModal.focus === "function") {
      try { lastFocusedElementBeforeModal.focus(); } catch {}
    } else if (authBadge) {
      authBadge.focus();
    }
    lastFocusedElementBeforeModal = null;
  }

  // =========================================================================
  // Conversation History Synchronization
  // =========================================================================

  async function loadHistory(refresh = false, resolveUncertain = false) {
    if (historyLoaded && !refresh) return true;
    if (historyLoading) {
      if (refresh) historyReloadPending = true;
      const loaded = await historyLoadPromise;
      return Boolean(loaded && historyLoaded && historySnapshot !== null);
    }

    historyLoading = true;
    const gen = historyGeneration;

    const loadPromise = (async () => {
      let loaded = false;
      try {
        const res = await fetch("/api/history", { headers: getAuthHeaders() });
        if (gen === historyGeneration && res.status === 401) {
          openAuthModal("Authentication required. Please enter your valid token.");
        } else if (gen === historyGeneration && res.ok) {
          const data = await res.json();
          if (gen !== historyGeneration) return false;
          const messages = Array.isArray(data.messages) ? data.messages : [];

          // Snapshot of canonical history
          const snapshot = JSON.stringify(messages.map((m) => ({
            role: m.role,
            content: m.content,
            tool_calls: m.tool_calls,
            timestamp: m.timestamp,
          })));

          // Check if history actually changed or first load
          if (!historyLoaded || snapshot !== historySnapshot) {
            // Reconcile DOM:
            const existingRows = chatMessages ? Array.from(chatMessages.querySelectorAll(".message-row")) : [];
            const preservedRows = existingRows.filter((row) => row.dataset.preserveOnHistoryRefresh === "true");

            // Remove all existing rows so canonical history is built in chronological order
            existingRows.forEach((row) => row.remove());

            // Check if there is a preserved cancelled assistant row
            const preservedCancelledRow = preservedRows.find(
              (r) => r.classList.contains("message-assistant") && r.dataset.preserveOnHistoryRefresh === "true"
            );

            // Append canonical messages from history
            for (let i = 0; i < messages.length; i++) {
              const m = messages[i];
              // If message has tool_calls with empty content
              if (m.role === "assistant" && (!m.content || !m.content.trim())) {
                if (i + 1 < messages.length && messages[i + 1].role === "assistant" && messages[i + 1].content) {
                  const combined = (messages[i + 1].tool_calls || []).concat(m.tool_calls || []);
                  messages[i + 1].tool_calls = Array.from(new Set(combined));
                  continue;
                }
                // If last message in history has tool_calls but no content (e.g. cancelled turn):
                if (preservedCancelledRow) {
                  // The preserved cancellation row will be appended at the end with its tool calls; skip duplicate empty bubble
                  continue;
                }
                // For observer clients without a local cancellation row:
                if (m.tool_calls && m.tool_calls.length > 0) {
                  m.content = "Stop requested. Any dispatched action may have taken effect; check the current state before retrying.";
                } else {
                  continue;
                }
              }

              appendMessage(m.role, m.content, m.tool_calls, m.timestamp, {
                timestampUnavailable: !m.timestamp,
              });
            }

            // Append any preserved rows that are not redundant with canonical history
            if (chatMessages) {
              preservedRows.forEach((row) => {
                if (row.classList.contains("message-user")) {
                  const userText = row.querySelector(".message-body")?.textContent?.trim();
                  const alreadyInHistory = messages.some((m) => m.role === "user" && String(m.content || "").trim() === userText);
                  if (!alreadyInHistory) {
                    chatMessages.appendChild(row);
                  } else if (activeChatRow === row) {
                    activeChatRow = null;
                  }
                } else if (row.classList.contains("message-assistant")) {
                  chatMessages.appendChild(row);
                }
              });
            }

            historySnapshot = snapshot;
          }

          historyUserMessageCounts = new Map();
          for (const message of messages) {
            if (message.role === "user") {
              const content = String(message.content || "");
              historyUserMessageCounts.set(content, (historyUserMessageCounts.get(content) || 0) + 1);
            }
          }

          historyLoaded = true;
          loaded = true;
        }
      } catch (err) {
        console.warn("Could not load history:", err);
      } finally {
        historyLoading = false;
        historyLoadPromise = null;
        if (historyReloadPending) {
          historyReloadPending = false;
          loaded = await loadHistory(historyLoaded);
        }
      }
      return loaded;
    })();

    historyLoadPromise = loadPromise;
    return await loadPromise;
  }

  function hasUncertainChatRows() {
    if (!chatMessages) return false;
    return Boolean(chatMessages.querySelector(
      '.message-row[data-reconcile-with-history="true"], .message-row[data-user-ack-required="true"]'
    ));
  }

  // =========================================================================
  // WebSocket Connection & Turn Serialization
  // =========================================================================

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status", { headers: getAuthHeaders() });
      if (res.ok) {
        const data = await res.json();
        updateTelemetry(data);
        return data;
      }
    } catch (err) {
      console.warn("Could not fetch status:", err);
    }
    return null;
  }

  function transmitChat(socket, message, row, requestId) {
    if (row) {
      row.dataset.historyBaselineCount = String(historyUserMessageCounts.get(message) || 0);
    }
    try {
      socket.send(JSON.stringify({
        type: "chat",
        message: message,
        request_id: requestId,
      }));
    } catch (err) {
      console.error("Failed to transmit chat via WebSocket:", err);
      activeRequestTransmitted = false;
      setTaskState("failed", "Could not send message over WebSocket.", err.message);
      return false;
    }

    activeRequestId = requestId;
    isSending = true;
    activeRequestTransmitted = true;
    activeChatRow = row;
    if (row) {
      row.dataset.chatSent = "true";
      chatRowsBySocket.set(socket, row);
    }
    setTaskState("working");
    startRunTimer();
    return true;
  }

  function flushPendingChat() {
    if (!pendingChatMessage || !chatReady || !ws || ws.readyState !== WebSocket.OPEN) return;
    const msg = pendingChatMessage;
    const row = pendingChatRow;
    const reqId = pendingChatRequestId;
    pendingChatMessage = null;
    pendingChatRow = null;
    pendingChatRequestId = null;
    if (pendingChatTimeout) {
      clearTimeout(pendingChatTimeout);
      pendingChatTimeout = null;
    }
    transmitChat(ws, msg, row, reqId);
  }

  async function connectWebSocket(force = false) {
    if (!force && ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
    if (!force && wsConnecting) return;

    const generation = ++wsGeneration;
    wsConnecting = true;
    chatReady = false;
    chatStatusVerified = false;
    chatHistoryVerified = false;

    if (ws) {
      try { ws.close(); } catch {}
      ws = null;
    }

    if (heartbeatTimer) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }

    const token = getStoredToken();
    if (token) {
      try {
        const response = await fetch("/api/auth/session", {
          method: "POST",
          headers: getAuthHeaders(),
        });
        if (generation !== wsGeneration) return;
        if (!response.ok) {
          wsConnecting = false;
          openAuthModal("Auth token was rejected. Please re-enter.");
          setConnectionStatus(false, "offline", "Auth Required");
          return;
        }
      } catch {
        if (generation !== wsGeneration) return;
        wsConnecting = false;
        setConnectionStatus(false, "offline", "Connection Failed");
        return;
      }
    }

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/api/ws`;

    try {
      ws = new WebSocket(wsUrl);
    } catch (err) {
      if (generation !== wsGeneration) return;
      wsConnecting = false;
      setConnectionStatus(false, "offline", "Connection Failed");
      return;
    }

    const socket = ws;

    socket.onopen = async () => {
      if (ws !== socket || generation !== wsGeneration) return;
      // Only reconcile an in-flight request if it was actually transmitted to the daemon
      // before this connection/reconnect. A request queued while connecting/reconnecting
      // has not been sent yet and must retain ownership through transmitChat.
      const initialInFlightRequestId = (activeRequestTransmitted && activeRequestId && activeRequestId !== pendingChatRequestId)
        ? activeRequestId
        : null;
      wsConnecting = false;
      if (reconnectTimer) {
        clearInterval(reconnectTimer);
        reconnectTimer = null;
      }

      // Heartbeat ping
      heartbeatTimer = setInterval(() => {
        if (ws === socket && socket.readyState === WebSocket.OPEN) {
          try {
            socket.send(JSON.stringify({ type: "ping" }));
          } catch {}
        }
      }, 25000);

      chatReady = false;
      const historyReady = await loadHistory(true);
      if (ws !== socket || generation !== wsGeneration || socket.readyState !== WebSocket.OPEN) return;
      chatHistoryVerified = historyReady;

      const status = await fetchStatus();
      if (ws !== socket || generation !== wsGeneration || socket.readyState !== WebSocket.OPEN) return;
      checkAuthStatus();
      chatStatusVerified = Boolean(status?.connected);

      chatReady = Boolean(
        historyReady &&
        chatStatusVerified &&
        status.system_state === "IDLE_LISTENING" &&
        !hasUncertainChatRows()
      );

      // Reconcile client-owned in-flight request after reconnect
      if (initialInFlightRequestId && activeRequestId === initialInFlightRequestId && isSending) {
        if (status?.active_chat_request_id === activeRequestId) {
          // Daemon is actively continuing this client's request
          setTaskState("working", "Reconnected. Adam is continuing your task…");
        } else {
          // Daemon finished the turn while disconnected. Reconcile with canonical history:
          let verifiedInHistory = false;
          if (historySnapshot) {
            try {
              const msgs = JSON.parse(historySnapshot);
              const userText = activeChatRow ? activeChatRow.querySelector(".message-body")?.textContent?.trim() : null;
              for (let i = msgs.length - 1; i >= 0; i--) {
                if (msgs[i].role === "user" && userText && String(msgs[i].content || "").trim() === userText) {
                  const hasAsstResponse = msgs.slice(i + 1).some(m => m.role === "assistant" && String(m.content || "").trim());
                  if (hasAsstResponse) {
                    verifiedInHistory = true;
                  }
                  break;
                }
              }
            } catch (err) {
              console.warn("History parse error during reconnect reconciliation:", err);
            }
          }

          stopRunTimer();
          isSending = false;
          activeRequestId = null;
          activeRequestTransmitted = false;
          if (activeChatRow) {
            delete activeChatRow.dataset.preserveOnHistoryRefresh;
            delete activeChatRow.dataset.optimisticChatMessage;
            activeChatRow = null;
          }

          if (verifiedInHistory) {
            setTaskState("completed", "Task run completed while reconnecting.");
          } else {
            setTaskState("failed", "Connection interrupted before task completed.");
          }
        }
      } else if (!isSending) {
        setTaskState(chatReady ? "ready" : currentTaskState);
      }

      // If pending message was queued during reconnect/handshake, flush it
      flushPendingChat();
    };

    socket.onmessage = (event) => {
      if (ws !== socket || generation !== wsGeneration) return;
      try {
        const data = JSON.parse(event.data);

        if (data.type === "pong") {
          return;
        } else if (data.type === "status") {
          updateTelemetry(data);
          setConnectionStatus(data.connected, data.mode, data.connected ? null : "Disconnected (No Live Daemon)");
          chatStatusVerified = Boolean(data.connected);
          if (chatStatusVerified && chatHistoryVerified && data.system_state === "IDLE_LISTENING") {
            chatReady = true;
            if (!isSending && (currentTaskState === "working" || currentTaskState === "starting" || currentTaskState === "stopping" || currentTaskState === "waiting on confirmation")) {
              setTaskState("ready");
            }
            flushPendingChat();
          }
        } else if (data.type === "history_changed") {
          // Another client or backend completed a turn. Synchronize canonical history.
          loadHistory(true).catch((err) => {
            console.warn("Could not reload history on history_changed:", err);
          });
        } else if (data.type === "state") {
          setRuntimeState(data.system_state);
          if (data.system_state === "IDLE_LISTENING" && chatReady) {
            flushPendingChat();
          }
        } else if (data.type === "tool_activity") {
          showToolActivity(data);
        } else if (data.type === "task_progress") {
          showTaskProgress(data);
        } else if (data.type === "cancel_ack") {
          if (data.request_id === activeRequestId) {
            if (data.cancelled) {
              setTaskState("stopping", "Stop accepted by daemon. Halting execution...");
            } else {
              const reason = data.error || "Stop could not be applied; the request may have already completed.";
              setTaskState("working", reason);
            }
          }
        } else if (data.type === "chat_response") {
          const responseRow = chatRowsBySocket.get(socket);
          chatRowsBySocket.delete(socket);

          if (data.request_id && data.request_id !== activeRequestId) {
            // Belongs to another request
            return;
          }

          stopRunTimer();
          isSending = false;

          const res = data.result || {};
          const toolsToShow = (res.tool_calls && res.tool_calls.length) ? res.tool_calls : [...activeRunTools];
          if (res.status === "completed") {
            appendMessage("assistant", res.response, toolsToShow);
            setTaskState("completed", "Task run completed.");
          } else if (res.status === "cancelled") {
            appendMessage(
              "assistant",
              res.response || "Stop requested. Any dispatched action may have taken effect; check the current state before retrying.",
              toolsToShow,
              null,
              { preserveOnHistoryRefresh: true }
            );
            setTaskState("cancelled", "Task run stopped.");
          } else if (res.status === "busy") {
            appendMessage("assistant", `⚠️ ${res.error || "Adam is currently busy."}`, null, null, { preserveOnHistoryRefresh: true });
            setTaskState("ready", `Adam is busy: ${res.error}`);
          } else {
            appendMessage("assistant", `❌ Error: ${res.error || "Execution error"}`, null, null, { preserveOnHistoryRefresh: true });
            setTaskState("failed", "Execution error.", res.error);
          }

          if (responseRow) {
            delete responseRow.dataset.preserveOnHistoryRefresh;
            delete responseRow.dataset.optimisticChatMessage;
            delete responseRow.dataset.chatSent;
          }

          activeChatRow = null;
          activeRequestId = null;
          activeRequestTransmitted = false;
          if (sendBtn) sendBtn.disabled = false;
        } else if (data.type === "error") {
          stopRunTimer();
          isSending = false;
          activeRequestTransmitted = false;
          activeChatRow = null;
          activeRequestId = null;
          setTaskState("failed", `WebSocket error: ${data.error || "Unknown"}`);
          appendMessage("assistant", `❌ Error: ${data.error || "WebSocket error"}`, null, null, {
            preserveOnHistoryRefresh: true,
          });
          if (sendBtn) sendBtn.disabled = false;
        }
      } catch (err) {
        console.error("WS message parse error:", err);
      }
    };

    socket.onclose = (event) => {
      if (ws !== socket || generation !== wsGeneration) return;
      wsConnecting = false;
      stopRunTimer();

      if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
      }

      for (const row of liveTools.values()) {
        if (row.dataset.toolRunning === "true") {
          row.dataset.toolRunning = "false";
          row.dataset.outcome = "cancelled";
        }
      }

      if (event.code === 4001 || event.code === 4401) {
        openAuthModal("Authentication expired or required.");
        setConnectionStatus(false, "offline", "Auth Required");
      } else {
        setConnectionStatus(false, "offline", "Disconnected (Reconnecting...)");
      }

      chatReady = false;
      chatStatusVerified = false;

      if (!reconnectTimer) {
        reconnectTimer = setInterval(() => connectWebSocket(), 3000);
      }
    };

    socket.onerror = () => {
      if (ws !== socket || generation !== wsGeneration) return;
      wsConnecting = false;
      stopRunTimer();
      setConnectionStatus(false, "offline", "Connection Error");
      chatReady = false;
      chatStatusVerified = false;
      try { socket.close(); } catch {}
    };
  }

  // =========================================================================
  // Action Handlers: Start Run & Stop Run
  // =========================================================================

  function generateRequestId() {
    if (typeof globalThis.crypto?.randomUUID === "function") {
      return `run-${globalThis.crypto.randomUUID().slice(0, 8)}`;
    }
    return `run-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  }

  async function startRun(text) {
    const trimmed = text.trim();
    if (!trimmed || isSending) return;

    const reqId = generateRequestId();
    activeRequestId = reqId;
    activeRequestTransmitted = false;
    activeRunTools = [];
    isSending = true;

    // Create optimistic user message row
    activeChatRow = appendMessage("user", trimmed, null, null, {
      preserveOnHistoryRefresh: true,
      requestId: reqId,
    });
    activeChatRow.dataset.chatRequestId = reqId;
    activeChatRow.dataset.optimisticChatMessage = "true";

    // Clear textarea
    if (chatInput) {
      chatInput.value = "";
      chatInput.style.height = "auto";
    }

    // Set UI run state
    setTaskState("starting");
    startRunTimer();

    if (ws && ws.readyState === WebSocket.OPEN && chatReady) {
      transmitChat(ws, trimmed, activeChatRow, reqId);
    } else {
      pendingChatMessage = trimmed;
      pendingChatRow = activeChatRow;
      pendingChatRequestId = reqId;
      setTaskState("starting", "Connecting to Adam daemon activity stream…");

      if (pendingChatTimeout) clearTimeout(pendingChatTimeout);
      pendingChatTimeout = setTimeout(() => {
        if (pendingChatMessage !== trimmed) return;
        const failedRow = pendingChatRow;
        pendingChatMessage = null;
        pendingChatRow = null;
        pendingChatRequestId = null;
        pendingChatTimeout = null;
        activeRequestId = null;
        activeRequestTransmitted = false;
        activeChatRow = null;
        isSending = false;
        stopRunTimer();
        setTaskState("failed", "Could not connect to Adam's live activity stream.");
        if (failedRow) {
          failedRow.classList.add("message-failed");
          failedRow.dataset.chatSendFailed = "true";
          delete failedRow.dataset.optimisticChatMessage;
          delete failedRow.dataset.preserveOnHistoryRefresh;
          const body = failedRow.querySelector(".message-body");
          if (body && !body.querySelector(".msg-fail-badge")) {
            const failBadge = document.createElement("div");
            failBadge.className = "msg-fail-badge";
            failBadge.textContent = "⚠️ Not sent (connection timed out)";
            body.appendChild(failBadge);
          }
        }
        appendMessage("assistant", "❌ Could not establish live stream connection. Your task was not sent.", null, null, {
          preserveOnHistoryRefresh: true,
        });
        if (sendBtn) sendBtn.disabled = false;
      }, 15000);

      if (!wsConnecting && (!ws || ws.readyState === WebSocket.CLOSED)) {
        connectWebSocket();
      }
    }
  }

  function stopActiveRun() {
    if (!activeRequestId || !isSending) return;

    setTaskState("stopping", "Stop requested. Signaling Adam daemon...");

    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({
          type: "cancel_chat",
          request_id: activeRequestId,
        }));
      } catch (err) {
        console.warn("Could not transmit cancel_chat:", err);
        setTaskState("working", "Could not send stop signal. Adam may still be running.");
      }
    }
  }

  // =========================================================================
  // Responsive Mobile Tab Navigation
  // =========================================================================

  const mobileMediaQuery = window.matchMedia("(max-width: 920px)");
  let currentActiveTab = "chat";

  function switchMobileTab(targetTab) {
    currentActiveTab = targetTab === "sidebar" ? "sidebar" : "chat";
    const isChat = currentActiveTab === "chat";
    const isMobile = mobileMediaQuery.matches;

    if (mobileTabChat) {
      mobileTabChat.classList.toggle("active", isChat);
      mobileTabChat.setAttribute("aria-selected", isChat ? "true" : "false");
      mobileTabChat.tabIndex = isChat ? 0 : -1;
    }

    if (mobileTabSidebar) {
      mobileTabSidebar.classList.toggle("active", !isChat);
      mobileTabSidebar.setAttribute("aria-selected", !isChat ? "true" : "false");
      mobileTabSidebar.tabIndex = !isChat ? 0 : -1;
    }

    if (mainLayout) {
      mainLayout.dataset.activeTab = isChat ? "chat" : "sidebar";
    }

    if (chatSection) {
      if (isMobile) {
        chatSection.setAttribute("role", "tabpanel");
        chatSection.setAttribute("aria-labelledby", "mobileTabChat");
        chatSection.setAttribute("aria-hidden", isChat ? "false" : "true");
        chatSection.tabIndex = isChat ? 0 : -1;
      } else {
        chatSection.removeAttribute("role");
        chatSection.removeAttribute("aria-labelledby");
        chatSection.removeAttribute("aria-hidden");
        chatSection.removeAttribute("tabindex");
      }
    }

    if (sidebarSection) {
      if (isMobile) {
        sidebarSection.setAttribute("role", "tabpanel");
        sidebarSection.setAttribute("aria-labelledby", "mobileTabSidebar");
        sidebarSection.setAttribute("aria-hidden", !isChat ? "false" : "true");
        sidebarSection.tabIndex = !isChat ? 0 : -1;
      } else {
        sidebarSection.removeAttribute("role");
        sidebarSection.removeAttribute("aria-labelledby");
        sidebarSection.removeAttribute("aria-hidden");
        sidebarSection.removeAttribute("tabindex");
      }
    }
  }

  function updateResponsiveTabs() {
    const isMobile = mobileMediaQuery.matches;
    if (isMobile) {
      if (mobileNav) mobileNav.removeAttribute("aria-hidden");
      switchMobileTab(currentActiveTab);
    } else {
      if (mobileNav) mobileNav.setAttribute("aria-hidden", "true");
      if (mainLayout) delete mainLayout.dataset.activeTab;
      if (chatSection) {
        chatSection.removeAttribute("role");
        chatSection.removeAttribute("aria-labelledby");
        chatSection.removeAttribute("aria-hidden");
        chatSection.removeAttribute("tabindex");
      }
      if (sidebarSection) {
        sidebarSection.removeAttribute("role");
        sidebarSection.removeAttribute("aria-labelledby");
        sidebarSection.removeAttribute("aria-hidden");
        sidebarSection.removeAttribute("tabindex");
      }
    }
  }

  if (mobileMediaQuery.addEventListener) {
    mobileMediaQuery.addEventListener("change", updateResponsiveTabs);
  } else if (mobileMediaQuery.addListener) {
    mobileMediaQuery.addListener(updateResponsiveTabs);
  }
  window.addEventListener("resize", updateResponsiveTabs);

  if (mobileTabChat && mobileTabSidebar) {
    const tabs = [mobileTabChat, mobileTabSidebar];
    mobileTabChat.addEventListener("click", () => switchMobileTab("chat"));
    mobileTabSidebar.addEventListener("click", () => switchMobileTab("sidebar"));

    tabs.forEach((tab, index) => {
      tab.addEventListener("keydown", (e) => {
        let newIdx = null;
        if (e.key === "ArrowRight" || e.key === "ArrowDown") {
          newIdx = (index + 1) % tabs.length;
        } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
          newIdx = (index - 1 + tabs.length) % tabs.length;
        } else if (e.key === "Home") {
          newIdx = 0;
        } else if (e.key === "End") {
          newIdx = tabs.length - 1;
        }

        if (newIdx !== null) {
          e.preventDefault();
          tabs[newIdx].focus();
          switchMobileTab(tabs[newIdx].dataset.tab);
        }
      });
    });
  }

  // =========================================================================
  // Event Listeners - Composer, Chips & Controls
  // =========================================================================

  if (chatForm) {
    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (chatInput) startRun(chatInput.value);
    });
  }

  if (chatInput) {
    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        startRun(chatInput.value);
      }
    });

    chatInput.addEventListener("input", () => {
      composerRevision++;
      chatInput.style.height = "auto";
      chatInput.style.height = `${Math.min(chatInput.scrollHeight, 160)}px`;
    });
  }

  // Stop button handlers (Banner Stop and Composer Stop)
  if (cancelChatBtn) {
    cancelChatBtn.addEventListener("click", stopActiveRun);
  }

  if (composerStopBtn) {
    composerStopBtn.addEventListener("click", stopActiveRun);
  }

  // Quick prompt chips
  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const prompt = chip.getAttribute("data-prompt");
      if (prompt) startRun(prompt);
    });
  });

  // Meeting Mode Buttons
  if (meetingStartBtn) {
    meetingStartBtn.addEventListener("click", () => {
      startRun("meeting mode on");
    });
  }

  if (meetingStopBtn) {
    meetingStopBtn.addEventListener("click", () => {
      startRun("meeting mode off");
    });
  }

  // Clear Chat View
  if (clearChatBtn) {
    clearChatBtn.addEventListener("click", () => {
      if (chatMessages) {
        chatMessages.querySelectorAll(".message-row").forEach((r) => r.remove());
        updateScrollButton();
      }
    });
  }

  // Auth Modal Triggers
  if (authBadge) {
    authBadge.addEventListener("click", () => openAuthModal());
  }

  if (closeAuthModalBtn) {
    closeAuthModalBtn.addEventListener("click", closeAuthModal);
  }

  if (authModal) {
    authModal.addEventListener("click", (e) => {
      if (e.target === authModal) closeAuthModal();
    });
    authModal.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeAuthModal();
        return;
      }
      if (e.key === "Tab") {
        const focusable = getModalFocusableElements(authModal);
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first || !authModal.contains(document.activeElement)) {
            e.preventDefault();
            last.focus();
          }
        } else {
          if (document.activeElement === last || !authModal.contains(document.activeElement)) {
            e.preventDefault();
            first.focus();
          }
        }
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && authModal && !authModal.classList.contains("hidden")) {
      e.preventDefault();
      closeAuthModal();
    }
  });

  if (toggleTokenVisibilityBtn && tokenInput) {
    toggleTokenVisibilityBtn.addEventListener("click", () => {
      tokenInput.type = tokenInput.type === "password" ? "text" : "password";
    });
  }

  if (saveTokenBtn) {
    saveTokenBtn.addEventListener("click", async () => {
      const token = tokenInput ? tokenInput.value.trim() : "";
      setStoredToken(token);
      if (authModalStatus) {
        authModalStatus.textContent = "Connecting with token...";
        authModalStatus.className = "auth-modal-status status-success";
        authModalStatus.classList.remove("hidden");
      }

      const authResult = await checkAuthStatus();
      if (authResult && authResult.auth_required && !authResult.authenticated) {
        if (authModalStatus) {
          authModalStatus.textContent = "Invalid token. Please check and try again.";
          authModalStatus.className = "auth-modal-status status-error";
        }
        return;
      }

      closeAuthModal();
      historyGeneration++;
      historyLoaded = false;
      historySnapshot = null;
      if (chatMessages) chatMessages.querySelectorAll(".message-row").forEach((r) => r.remove());
      connectWebSocket(true);
    });
  }

  if (clearTokenBtn) {
    clearTokenBtn.addEventListener("click", async () => {
      const token = getStoredToken();
      if (token) {
        try {
          await fetch("/api/auth/session", { method: "DELETE", headers: getAuthHeaders() });
        } catch {}
      }
      setStoredToken("");
      if (tokenInput) tokenInput.value = "";
      if (authModalStatus) {
        authModalStatus.textContent = "Token cleared.";
        authModalStatus.className = "auth-modal-status status-success";
        authModalStatus.classList.remove("hidden");
      }
      checkAuthStatus();
      historyGeneration++;
      historyLoaded = false;
      historySnapshot = null;
      if (chatMessages) chatMessages.querySelectorAll(".message-row").forEach((r) => r.remove());
      connectWebSocket(true);
    });
  }

  // =========================================================================
  // Startup Lifecycle
  // =========================================================================

  updateResponsiveTabs();
  checkAuthStatus();
  fetchStatus();
  loadHistory();
  connectWebSocket();

  window.addEventListener("pagehide", () => {
    stopRunTimer();
  });
})();
