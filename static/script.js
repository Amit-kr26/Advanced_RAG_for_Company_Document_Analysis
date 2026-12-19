const elements = {
  themeToggle: document.getElementById("theme-toggle"),
  apiKey: document.getElementById("api-key-input"),
  corpusSelect: document.getElementById("corpus-select"),
  corpusList: document.getElementById("corpus-list"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  fileList: document.getElementById("file-list"),
  uploadBtn: document.getElementById("upload-btn"),
  addVersionBtn: document.getElementById("add-version-btn"),
  deleteCorpusBtn: document.getElementById("delete-corpus-btn"),
  jobStatus: document.getElementById("job-status"),
  questionForm: document.getElementById("question-form"),
  questionInput: document.getElementById("question-input"),
  schemaSelect: document.getElementById("schema-select"),
  askBtn: document.getElementById("ask-btn"),
  answer: document.getElementById("answer"),
};

let selectedFiles = [];

function storedTheme() {
  try {
    return localStorage.getItem("theme");
  } catch (_err) {
    return null;
  }
}

function saveTheme(value) {
  try {
    localStorage.setItem("theme", value);
  } catch (_err) {
    return;
  }
}

function applyTheme(value) {
  document.documentElement.dataset.theme = value;
  elements.themeToggle.setAttribute("aria-pressed", String(value === "dark"));
}

function initTheme() {
  const saved = storedTheme();
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
    return;
  }
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(prefersDark ? "dark" : "light");
}

function apiHeaders(extra) {
  const headers = Object.assign({}, extra || {});
  const key = elements.apiKey.value.trim();
  if (key) {
    headers["X-API-Key"] = key;
  }
  return headers;
}

async function apiJson(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs || 120000);
  let response;
  try {
    response = await fetch(url, Object.assign({}, options || {}, { signal: controller.signal }));
  } catch (err) {
    clearTimeout(timer);
    if (err && err.name === "AbortError") {
      throw new Error("Request timed out");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
  let data = null;
  try {
    data = await response.json();
  } catch (_err) {
    data = null;
  }
  if (!response.ok) {
    const message = data && data.error ? data.error.message : `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data;
}

function setStatus(element, message, isError) {
  element.textContent = message || "";
  element.classList.toggle("error-text", Boolean(isError));
}

function formatFileSize(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function renderFileList() {
  elements.fileList.textContent = "";
  for (const file of selectedFiles) {
    const item = document.createElement("li");
    item.textContent = `${file.name} (${formatFileSize(file.size)})`;
    elements.fileList.appendChild(item);
  }
}

function setSelectedFiles(files) {
  selectedFiles = Array.from(files || []);
  renderFileList();
}

async function loadCorpora(selectId) {
  const data = await apiJson("/api/v1/corpora", { headers: apiHeaders() });
  const corpora = data.corpora || [];
  elements.corpusSelect.textContent = "";
  elements.corpusList.textContent = "";
  if (!corpora.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No corpus available";
    elements.corpusSelect.appendChild(option);
    elements.corpusList.textContent = "No corpora yet. Upload PDFs to create one.";
    return;
  }
  for (const corpus of corpora) {
    const option = document.createElement("option");
    option.value = corpus.corpus_id;
    const names = (corpus.documents || []).map((doc) => doc.filename || doc.document_id).join(", ");
    option.textContent = `${corpus.corpus_id} v${corpus.version} (${corpus.document_count} docs)`;
    elements.corpusSelect.appendChild(option);
    const line = document.createElement("div");
    line.textContent = `${option.textContent}: ${names}`;
    elements.corpusList.appendChild(line);
  }
  const target = selectId && corpora.some((corpus) => corpus.corpus_id === selectId) ? selectId : corpora[corpora.length - 1].corpus_id;
  elements.corpusSelect.value = target;
}

async function pollJob(jobId, corpusId) {
  let consecutiveErrors = 0;
  for (let attempt = 0; attempt < 1800; attempt += 1) {
    let job;
    try {
      job = await apiJson(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { headers: apiHeaders() }, 30000);
      consecutiveErrors = 0;
    } catch (err) {
      consecutiveErrors += 1;
      if (consecutiveErrors >= 5) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 2000 * consecutiveErrors));
      continue;
    }
    const label = job.stage || job.status;
    setStatus(elements.jobStatus, `Processing (${label})...`, false);
    if (job.status === "ready") {
      setStatus(elements.jobStatus, "Processing complete. You can ask questions now.", false);
      await loadCorpora(corpusId);
      elements.questionInput.focus();
      return;
    }
    if (job.status === "failed") {
      throw new Error(job.error || "Processing failed");
    }
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
  throw new Error("Processing timed out waiting for completion");
}

async function submitFiles(targetUrl, button) {
  if (!selectedFiles.length) {
    setStatus(elements.jobStatus, "Select at least one document first.", true);
    elements.fileInput.focus();
    return;
  }
  button.disabled = true;
  try {
    const form = new FormData();
    for (const file of selectedFiles) {
      form.append("files", file);
    }
    const created = await apiJson(targetUrl, {
      method: "POST",
      headers: apiHeaders(),
      body: form,
    }, 600000);
    setStatus(elements.jobStatus, "Upload accepted. Processing...", false);
    await pollJob(created.job_id, created.corpus_id);
    selectedFiles = [];
    elements.fileInput.value = "";
    renderFileList();
  } catch (err) {
    setStatus(elements.jobStatus, err.message, true);
  } finally {
    button.disabled = false;
  }
}

async function handleUpload() {
  await submitFiles("/api/v1/corpora", elements.uploadBtn);
}

async function handleAddVersion() {
  const corpusId = elements.corpusSelect.value;
  if (!corpusId) {
    setStatus(elements.jobStatus, "Select a corpus first.", true);
    return;
  }
  await submitFiles(`/api/v1/corpora/${encodeURIComponent(corpusId)}/versions`, elements.addVersionBtn);
}

async function handleDeleteCorpus() {
  const corpusId = elements.corpusSelect.value;
  if (!corpusId) {
    setStatus(elements.jobStatus, "Select a corpus first.", true);
    return;
  }
  if (!window.confirm(`Delete corpus ${corpusId} and all of its versions?`)) {
    return;
  }
  elements.deleteCorpusBtn.disabled = true;
  try {
    await apiJson(`/api/v1/corpora/${encodeURIComponent(corpusId)}`, {
      method: "DELETE",
      headers: apiHeaders(),
    });
    setStatus(elements.jobStatus, "Corpus deleted.", false);
    elements.answer.textContent = "";
    await loadCorpora();
  } catch (err) {
    setStatus(elements.jobStatus, err.message, true);
  } finally {
    elements.deleteCorpusBtn.disabled = false;
  }
}

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }
  return node;
}

function formatAnswerValue(value, schema) {
  if (value === "N/A" || value === null || value === undefined) {
    return "N/A";
  }
  if (typeof value === "boolean") {
    return value ? "Yes" : "No";
  }
  if (schema === "boolean") {
    return String(value);
  }
  if (typeof value === "number") {
    return new Intl.NumberFormat(undefined, { maximumFractionDigits: 20 }).format(value);
  }
  if (typeof value === "string" && /^-?\d+(\.\d+)?$/.test(value)) {
    const negative = value.startsWith("-");
    const unsigned = negative ? value.slice(1) : value;
    const parts = unsigned.split(".");
    const grouped = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    return (negative ? "-" : "") + grouped + (parts.length > 1 ? "." + parts[1] : "");
  }
  return String(value);
}

function renderComparative(container, comparative) {
  if (!comparative || !Array.isArray(comparative.companies)) {
    return;
  }
  const table = el("table", null, "comparative");
  const headRow = document.createElement("tr");
  for (const heading of ["Company", "Value", "Currency", "Period", "Status"]) {
    headRow.appendChild(el("th", heading));
  }
  const thead = document.createElement("thead");
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  for (const entry of comparative.companies) {
    const row = document.createElement("tr");
    row.appendChild(el("td", entry.company));
    let valueText = entry.value === null || entry.value === undefined ? "-" : formatAnswerValue(String(entry.value), "number");
    row.appendChild(el("td", valueText));
    row.appendChild(el("td", entry.currency || "-"));
    row.appendChild(el("td", entry.fiscal_period || "-"));
    row.appendChild(el("td", (entry.status || "unknown") + (entry.reason ? ` (${entry.reason})` : "")));
    tbody.appendChild(row);
  }
  table.appendChild(tbody);
  container.appendChild(table);
}

function renderAnswer(result) {
  elements.answer.textContent = "";
  const badge = el("span", result.status || "unknown", result.status === "answered" ? "status-badge" : "status-badge bad");
  elements.answer.appendChild(badge);
  if (Array.isArray(result.final_answer)) {
    const list = el("ul", null, "chip-list");
    for (const item of result.final_answer) {
      list.appendChild(el("li", item));
    }
    elements.answer.appendChild(list);
  } else {
    elements.answer.appendChild(el("p", formatAnswerValue(result.final_answer, result.schema), "final-answer"));
  }
  if (result.reasoning_summary) {
    const details = document.createElement("details");
    const summary = el("summary", "Why this answer");
    details.appendChild(summary);
    details.appendChild(el("p", result.reasoning_summary));
    elements.answer.appendChild(details);
  }
  renderComparative(elements.answer, result.comparative);
  if (Array.isArray(result.citations) && result.citations.length) {
    elements.answer.appendChild(el("h3", "Sources"));
    const list = el("ul", null, "citation-list");
    for (const citation of result.citations) {
      const item = document.createElement("li");
      const label = `${citation.filename || citation.document_id || "Unknown document"} p.${citation.page === null || citation.page === undefined ? "?" : citation.page}`;
      item.appendChild(el("div", label));
      if (citation.quote) {
        item.appendChild(el("blockquote", citation.quote));
      }
      list.appendChild(item);
    }
    elements.answer.appendChild(list);
  }
  if (result.verification && Array.isArray(result.verification.issues) && result.verification.issues.length) {
    const warning = el("p", `Verification: ${result.verification.issues.join("; ")}`, "error-text");
    elements.answer.appendChild(warning);
  }
}

async function handleAsk(event) {
  event.preventDefault();
  const corpusId = elements.corpusSelect.value;
  if (!corpusId) {
    setStatus(elements.jobStatus, "Upload and process PDFs first.", true);
    return;
  }
  elements.askBtn.disabled = true;
  elements.answer.textContent = "Thinking...";
  try {
    const result = await apiJson(`/api/v1/corpora/${encodeURIComponent(corpusId)}/questions`, {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        question: elements.questionInput.value,
        schema: elements.schemaSelect.value,
      }),
    });
    renderAnswer(result);
  } catch (err) {
    elements.answer.textContent = "";
    elements.answer.appendChild(el("p", err.message, "error-text"));
  } finally {
    elements.askBtn.disabled = false;
  }
}

function init() {
  initTheme();
  elements.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    saveTheme(next);
  });
  elements.fileInput.addEventListener("change", () => setSelectedFiles(elements.fileInput.files));
  elements.dropzone.addEventListener("dragenter", (event) => {
    event.preventDefault();
    elements.dropzone.classList.add("dragging");
  });
  elements.dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    elements.dropzone.classList.add("dragging");
  });
  elements.dropzone.addEventListener("dragleave", () => {
    elements.dropzone.classList.remove("dragging");
  });
  elements.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    elements.dropzone.classList.remove("dragging");
    const dropped = event.dataTransfer ? Array.from(event.dataTransfer.files || []) : [];
    const allowed = [".pdf", ".csv", ".docx", ".html", ".htm"];
    const accepted = dropped.filter((file) => allowed.some((ext) => file.name.toLowerCase().endsWith(ext)));
    if (accepted.length !== dropped.length) {
      setStatus(elements.jobStatus, "Only PDF, CSV, DOCX and HTML files are accepted; others were ignored.", true);
    }
    setSelectedFiles(accepted);
  });
  elements.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      elements.fileInput.click();
    }
  });
  let savedKey = null;
  try {
    savedKey = sessionStorage.getItem("apiKey");
  } catch (_err) {
    savedKey = null;
  }
  if (savedKey) {
    elements.apiKey.value = savedKey;
  }
  elements.apiKey.addEventListener("change", () => {
    try {
      sessionStorage.setItem("apiKey", elements.apiKey.value.trim());
    } catch (_err) {
      return;
    }
    loadCorpora(elements.corpusSelect.value || undefined).catch((err) => setStatus(elements.jobStatus, err.message, true));
  });
  elements.uploadBtn.addEventListener("click", handleUpload);
  elements.addVersionBtn.addEventListener("click", handleAddVersion);
  elements.deleteCorpusBtn.addEventListener("click", handleDeleteCorpus);
  elements.questionForm.addEventListener("submit", handleAsk);
  loadCorpora().catch((err) => setStatus(elements.jobStatus, err.message, true));
}

init();
