const API = {
  status: () => fetch("/api/kb/status").then(handleResponse),
  upload: (files, dropOld) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("drop_old", dropOld ? "true" : "false");
    return fetch("/api/kb/upload", { method: "POST", body: form }).then(handleResponse);
  },
  ask: (question, topK) =>
    fetch("/api/chat/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK }),
    }).then(handleResponse),
  askStream: async (question, topK, handlers) => {
    const res = await fetch("/api/chat/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK }),
    });

    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(formatError(data.detail) || `请求失败 (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data: ")) continue;
        const payload = JSON.parse(line.slice(6));
        if (payload.type === "sources") handlers.onSources?.(payload.sources);
        else if (payload.type === "token") handlers.onToken?.(payload.content);
        else if (payload.type === "done") handlers.onDone?.();
        else if (payload.type === "error") throw new Error(payload.message);
      }
    }
  },
};

async function handleResponse(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = formatError(data.detail);
    throw new Error(detail || `请求失败 (${res.status})`);
  }
  return data;
}

function formatError(detail) {
  if (!detail) return null;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => d.msg || JSON.stringify(d)).join("；");
  }
  return JSON.stringify(detail);
}

/* DOM refs */
const kbStatusEl = document.getElementById("kbStatus");
const uploadZone = document.getElementById("uploadZone");
const fileInput = document.getElementById("fileInput");
const pickFiles = document.getElementById("pickFiles");
const fileList = document.getElementById("fileList");
const uploadBtn = document.getElementById("uploadBtn");
const dropOldCheck = document.getElementById("dropOld");
const rebuildResult = document.getElementById("rebuildResult");
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const topKInput = document.getElementById("topK");
const toast = document.getElementById("toast");

let selectedFiles = [];
let isAsking = false;

/* Init */
checkStatus();
setInterval(checkStatus, 30000);

/* KB Status */
async function checkStatus() {
  const dot = kbStatusEl.querySelector(".status-dot");
  const text = kbStatusEl.querySelector(".status-text");
  dot.className = "status-dot loading";
  text.textContent = "检查连接中…";

  try {
    const data = await API.status();
    if (data.milvus_connected) {
      dot.className = "status-dot ok";
      text.textContent = `向量库已连接 · ${data.collection_name}`;
    } else {
      dot.className = "status-dot error";
      text.textContent = "向量库未连接";
      text.title = data.message;
    }
  } catch {
    dot.className = "status-dot error";
    text.textContent = "无法连接后端";
  }
}

/* File upload */
pickFiles.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

uploadZone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  addFiles([...fileInput.files]);
  fileInput.value = "";
});

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("dragover");
});

uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("dragover");
});

uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("dragover");
  addFiles([...e.dataTransfer.files]);
});

function addFiles(files) {
  const allowed = [".doc", ".docx", ".txt", ".pdf", ".png", ".jpg", ".jpeg", ".bmp"];
  for (const f of files) {
    const ext = "." + f.name.split(".").pop().toLowerCase();
    if (!allowed.includes(ext)) {
      showToast(`不支持的文件类型：${f.name}`, "error");
      continue;
    }
    if (!selectedFiles.some((s) => s.name === f.name && s.size === f.size)) {
      selectedFiles.push(f);
    }
  }
  renderFileList();
}

function renderFileList() {
  fileList.innerHTML = "";
  selectedFiles.forEach((f, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span title="${f.name}">${truncate(f.name, 28)}</span>
      <button class="remove-btn" data-i="${i}" title="移除">×</button>`;
    fileList.appendChild(li);
  });
  uploadBtn.disabled = selectedFiles.length === 0;

  fileList.querySelectorAll(".remove-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedFiles.splice(Number(btn.dataset.i), 1);
      renderFileList();
    });
  });
}

uploadBtn.addEventListener("click", async () => {
  if (!selectedFiles.length) return;
  uploadBtn.disabled = true;
  uploadBtn.textContent = "处理中，请稍候…";
  rebuildResult.classList.add("hidden");

  try {
    const data = await API.upload(selectedFiles, dropOldCheck.checked);
    showRebuildResult(data);
    selectedFiles = [];
    renderFileList();
    showToast(data.success ? "知识库重建完成" : data.message, data.success ? "success" : "error");
    checkStatus();
  } catch (e) {
    showRebuildResult({ success: false, message: e.message });
    showToast(e.message, "error");
  } finally {
    uploadBtn.textContent = "上传并重建知识库";
    uploadBtn.disabled = selectedFiles.length === 0;
  }
});

function showRebuildResult(data) {
  rebuildResult.classList.remove("hidden", "success", "error");
  rebuildResult.classList.add(data.success ? "success" : "error");

  let html = `<h4>${data.success ? "✅ 重建成功" : "⚠️ 重建未完成"}</h4>
    <p>${escapeHtml(data.message)}</p>`;

  if (data.documents_count !== undefined) {
    html += `<p class="stat">文档 ${data.documents_count} 个 · 文本块 ${data.chunks_count} 个 · ${escapeHtml(data.collection_name)}</p>`;
  }
  if (data.failed_files?.length) {
    html += `<p class="stat">失败 ${data.failed_files.length} 个文件</p>`;
  }
  rebuildResult.innerHTML = html;
}

/* Chat */
document.querySelectorAll(".example-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    questionInput.value = btn.dataset.q;
    questionInput.focus();
  });
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question || isAsking) return;

  clearWelcome();
  appendMessage("user", question);
  questionInput.value = "";

  isAsking = true;
  sendBtn.disabled = true;

  let msgEl = null;
  let answerText = "";
  let sources = null;

  try {
    const topK = parseInt(topKInput.value, 10) || 5;
    msgEl = createStreamingMessage();

    await API.askStream(question, topK, {
      onSources: (s) => {
        sources = s;
      },
      onToken: (token) => {
        answerText += token;
        updateStreamingMessage(msgEl, answerText);
      },
      onDone: () => {
        finalizeStreamingMessage(msgEl, sources);
      },
    });
  } catch (err) {
    if (msgEl) msgEl.remove();
    appendMessage("assistant", `❌ ${err.message}`);
  } finally {
    isAsking = false;
    sendBtn.disabled = false;
  }
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

function clearWelcome() {
  const welcome = chatMessages.querySelector(".welcome");
  if (welcome) welcome.remove();
}

function appendMessage(role, text, sources) {
  const div = document.createElement("div");
  div.className = `message ${role}`;

  const label = role === "user" ? "您" : "助手";
  let html = `<div class="message-label">${label}</div>
    <div class="message-bubble">${escapeHtml(text)}</div>`;

  if (sources?.length) {
    html += renderSourcesHtml(sources);
  }

  div.innerHTML = html;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return div;
}

function renderSourcesHtml(sources) {
  let html = `<div class="sources"><div class="sources-title">引用来源 (${sources.length})</div>`;
  sources.forEach((s) => {
    html += `<div class="source-card">
      <div class="file-name">📎 ${escapeHtml(s.file_name || "未知文件")}</div>
      <div class="content">${escapeHtml(s.content)}</div>
    </div>`;
  });
  html += `</div>`;
  return html;
}

function createStreamingMessage() {
  const div = document.createElement("div");
  div.className = "message assistant";
  div.innerHTML = `<div class="message-label">助手</div>
    <div class="message-bubble streaming"></div>`;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return div;
}

function updateStreamingMessage(el, text) {
  const bubble = el.querySelector(".message-bubble");
  bubble.textContent = text;
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function finalizeStreamingMessage(el, sources) {
  const bubble = el.querySelector(".message-bubble");
  bubble.classList.remove("streaming");
  if (sources?.length) {
    el.insertAdjacentHTML("beforeend", renderSourcesHtml(sources));
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }
}

function appendTyping() {
  const div = document.createElement("div");
  div.className = "message assistant";
  div.innerHTML = `<div class="message-label">助手</div>
    <div class="message-bubble"><div class="typing"><span></span><span></span><span></span></div></div>`;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return div;
}

/* Utils */
function escapeHtml(str) {
  const d = document.createElement("div");
  d.textContent = str;
  return d.innerHTML;
}

function truncate(str, len) {
  return str.length > len ? str.slice(0, len - 3) + "..." : str;
}

let toastTimer;
function showToast(msg, type = "") {
  toast.textContent = msg;
  toast.className = `toast ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.add("hidden"), 4000);
}
