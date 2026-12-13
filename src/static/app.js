// ---------- theme ----------
const themeBtn = document.getElementById("theme-toggle");
const storedTheme = localStorage.getItem("theme");
if (storedTheme) document.documentElement.setAttribute("data-theme", storedTheme);
if (themeBtn) {
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("theme", next);
  });
}

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.querySelector(`.tab-panel[data-panel="${tab.dataset.tab}"]`).classList.add("active");
    if (tab.dataset.tab === "topwords") loadTopWords();
    if (tab.dataset.tab === "history") renderHistory();
  });
});

// ---------- classify tab ----------
const emailEl = document.getElementById("email");
const thresholdEl = document.getElementById("threshold");
const thresholdValueEl = document.getElementById("threshold-value");
const btnEl = document.getElementById("classify-btn");
const liveEl = document.getElementById("live-classify");
const copyLinkBtn = document.getElementById("copy-link-btn");

const resultEl = document.getElementById("result");
const verdictEl = document.getElementById("verdict");
const pSpamEl = document.getElementById("p-spam");
const pHamEl = document.getElementById("p-ham");
const barSpamEl = document.getElementById("bar-spam");
const barHamEl = document.getElementById("bar-ham");
const sparklineEl = document.getElementById("sparkline");
const vocabStatsEl = document.getElementById("vocab-stats");
const oovSampleEl = document.getElementById("oov-sample");

const highlightCard = document.getElementById("highlight-card");
const highlightedEl = document.getElementById("highlighted-text");

let lastExplain = null;

function updateThresholdDisplay() {
  thresholdValueEl.textContent = Number(thresholdEl.value).toFixed(2);
  if (lastExplain) renderSparkline(lastExplain.p_spam);
}
thresholdEl.addEventListener("input", updateThresholdDisplay);
updateThresholdDisplay();

document.querySelectorAll(".example").forEach((btn) => {
  btn.addEventListener("click", () => {
    emailEl.value = btn.textContent.trim();
    emailEl.focus();
    classify();
  });
});

function renderSparkline(pSpam) {
  const t = parseFloat(thresholdEl.value);
  const ticks = [];
  for (let i = 0.05; i <= 0.951; i += 0.05) {
    const cls = pSpam >= i ? "spam" : "ham";
    const cur = Math.abs(i - t) < 0.025 ? " current" : "";
    ticks.push(`<div class="tick ${cls}${cur}" title="threshold ${i.toFixed(2)}"></div>`);
  }
  sparklineEl.innerHTML = ticks.join("");
}

function renderHighlighted(text, contributions) {
  const byWord = {};
  let maxAbs = 0;
  contributions.forEach((c) => {
    byWord[c.word] = c.contribution;
    if (Math.abs(c.contribution) > maxAbs) maxAbs = Math.abs(c.contribution);
  });
  if (maxAbs === 0) maxAbs = 1;

  // tokenize preserving whitespace and non-word chars
  const parts = text.split(/(\s+|[^\sA-Za-z0-9']+)/g);
  const html = parts.map((seg) => {
    if (!seg) return "";
    const key = seg.toLowerCase();
    if (byWord.hasOwnProperty(key)) {
      const v = byWord[key];
      const cls = v > 0 ? "tok-spam" : "tok-ham";
      const strength = Math.min(1, Math.abs(v) / maxAbs);
      const alpha = 0.15 + 0.6 * strength;
      const color = v > 0
        ? `rgba(214,39,40,${alpha.toFixed(3)})`
        : `rgba(44,160,44,${alpha.toFixed(3)})`;
      return `<span class="${cls}" style="background:${color}" title="contribution ${v.toFixed(3)}">${escapeHtml(seg)}</span>`;
    }
    return escapeHtml(seg);
  }).join("");
  highlightedEl.innerHTML = html;
}

async function classify() {
  const text = emailEl.value.trim();
  if (!text) {
    resultEl.classList.add("hidden");
    highlightCard.classList.add("hidden");
    return;
  }
  btnEl.disabled = true;
  btnEl.textContent = "Classifying...";
  try {
    const resp = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, threshold: parseFloat(thresholdEl.value) }),
    });
    const data = await resp.json();

    if (!resp.ok) {
      verdictEl.textContent = data.message || "Something went wrong.";
      verdictEl.className = "verdict";
      resultEl.classList.remove("hidden");
      return;
    }

    lastExplain = data;
    const isSpam = data.verdict === "SPAM";
    verdictEl.className = "verdict " + (isSpam ? "spam" : "ham");
    verdictEl.innerHTML = `${data.verdict}<small>P(spam) = ${data.p_spam.toFixed(4)} · threshold = ${data.threshold.toFixed(2)}</small>`;
    pSpamEl.textContent = data.p_spam.toFixed(4);
    pHamEl.textContent = data.p_ham.toFixed(4);
    barSpamEl.style.width = (data.p_spam * 100).toFixed(1) + "%";
    barHamEl.style.width  = (data.p_ham  * 100).toFixed(1) + "%";
    renderSparkline(data.p_spam);

    const e = data.explain;
    if (e && e.contributions) {
      vocabStatsEl.textContent =
        `${e.in_vocab_count} unique in-vocab tokens · ${e.oov_count} out-of-vocab`;
      oovSampleEl.textContent = e.oov_count
        ? `OOV sample: ${e.oov_sample.slice(0, 10).join(", ")}` : "";
      renderHighlighted(text, e.contributions);
      highlightCard.classList.remove("hidden");
    }
    resultEl.classList.remove("hidden");
    saveHistory({ text, ...data });
  } catch (err) {
    verdictEl.textContent = "Request failed: " + err.message;
    verdictEl.className = "verdict";
    resultEl.classList.remove("hidden");
  } finally {
    btnEl.disabled = false;
    btnEl.textContent = "Classify";
  }
}
btnEl.addEventListener("click", classify);
emailEl.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") classify();
});

// live classify (debounced)
let liveTimer = null;
emailEl.addEventListener("input", () => {
  if (!liveEl.checked) return;
  clearTimeout(liveTimer);
  liveTimer = setTimeout(classify, 350);
});

// copy shareable link
copyLinkBtn.addEventListener("click", async () => {
  const params = new URLSearchParams({
    text: emailEl.value,
    threshold: thresholdEl.value,
  });
  const url = `${location.origin}${location.pathname}#${params.toString()}`;
  try {
    await navigator.clipboard.writeText(url);
    copyLinkBtn.textContent = "Copied!";
    setTimeout(() => (copyLinkBtn.textContent = "Copy link"), 1500);
  } catch {
    prompt("Copy this URL:", url);
  }
});

// restore from URL hash
if (location.hash) {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.has("text")) emailEl.value = p.get("text");
  if (p.has("threshold")) {
    thresholdEl.value = p.get("threshold");
    updateThresholdDisplay();
  }
  if (emailEl.value.trim()) classify();
}

// ---------- batch tab ----------
const batchInput = document.getElementById("batch-input");
const batchBtn = document.getElementById("batch-btn");
const batchThreshold = document.getElementById("batch-threshold");
const batchThresholdValue = document.getElementById("batch-threshold-value");
const batchResult = document.getElementById("batch-result");
const batchBody = document.getElementById("batch-body");
const batchCount = document.getElementById("batch-count");
const uploadInput = document.getElementById("upload-input");

batchThreshold.addEventListener("input", () => {
  batchThresholdValue.textContent = Number(batchThreshold.value).toFixed(2);
});

// list of {name, content} uploaded via the file input on the Batch tab
const uploadedFiles = [];
const uploadedFilesListEl = document.getElementById("uploaded-files-list");

function renderUploadedFiles() {
  if (!uploadedFiles.length) {
    uploadedFilesListEl.innerHTML = "";
    uploadedFilesListEl.classList.remove("has-items");
    return;
  }
  uploadedFilesListEl.classList.add("has-items");
  uploadedFilesListEl.innerHTML = uploadedFiles.map((f, i) => {
    const preview = f.content.length > 140
      ? f.content.slice(0, 137).replace(/\s+/g, " ") + "..."
      : f.content.replace(/\s+/g, " ");
    return `
      <div class="uploaded-file" data-idx="${i}">
        <svg class="uploaded-file-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
          <polyline points="14 2 14 8 20 8"/>
        </svg>
        <div class="uploaded-file-body">
          <div class="uploaded-file-name">${escapeHtml(f.name)}</div>
          <div class="uploaded-file-preview">${escapeHtml(preview)}</div>
        </div>
        <button type="button" class="uploaded-file-remove" aria-label="Remove" title="Remove">&times;</button>
      </div>`;
  }).join("");
  uploadedFilesListEl.querySelectorAll(".uploaded-file-remove").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const idx = parseInt(e.target.closest(".uploaded-file").dataset.idx, 10);
      uploadedFiles.splice(idx, 1);
      renderUploadedFiles();
    });
  });
}

batchBtn.addEventListener("click", async () => {
  const typed = batchInput.value.split("\n").map((s) => s.trim()).filter(Boolean);
  const fileEntries = uploadedFiles.map((f) => ({ text: f.content, source: f.name }));
  const typedEntries = typed.map((t) => ({ text: t, source: null }));
  const all = [...typedEntries, ...fileEntries];
  if (!all.length) return;

  batchBtn.disabled = true;
  batchBtn.textContent = "Classifying...";
  try {
    const resp = await fetch("/batch-classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        texts: all.map((e) => e.text),
        threshold: parseFloat(batchThreshold.value),
      }),
    });
    const data = await resp.json();
    if (!resp.ok) { alert(data.message || data.error || "batch failed"); return; }

    const threshold = data.threshold;
    batchCount.textContent = data.results.length;
    batchBody.innerHTML = data.results.map((r, i) => {
      const src = all[i]?.source;
      const label = src
        ? `<span class="batch-source" title="from ${escapeHtml(src)}">${escapeHtml(src)}</span>`
        : "";
      return `
        <tr>
          <td><span class="batch-verdict ${r.verdict.toLowerCase()}">${r.verdict}</span></td>
          <td>${r.p_spam.toFixed(4)}</td>
          <td>${label}${escapeHtml(r.text)}</td>
        </tr>`;
    }).join("");
    batchResult.classList.remove("hidden");

    // persist each result to the History tab
    data.results.forEach((r, i) => {
      const src = all[i]?.source;
      saveHistory({
        text: src ? `[${src}] ${r.text}` : r.text,
        verdict: r.verdict,
        p_spam: r.p_spam,
        threshold,
      });
    });
  } catch (err) {
    alert("Batch classify failed: " + err.message);
  } finally {
    batchBtn.disabled = false;
    batchBtn.textContent = "Classify all";
  }
});

function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsText(file);
  });
}

uploadInput.addEventListener("change", async () => {
  const files = Array.from(uploadInput.files || []);
  if (!files.length) return;

  const accepted = [];
  const rejected = [];
  const tooLarge = [];
  for (const f of files) {
    if (!f.name.toLowerCase().endsWith(".txt")) rejected.push(f.name);
    else if (f.size > 1_000_000) tooLarge.push(f.name);
    else accepted.push(f);
  }

  const notes = [];
  if (rejected.length) notes.push("Skipped (not .txt): " + rejected.join(", "));
  if (tooLarge.length) notes.push("Skipped (over 1 MB): " + tooLarge.join(", "));

  const empty = [];
  for (const f of accepted) {
    try {
      const raw = await readFileAsText(f);
      const content = raw.trim();
      if (content) uploadedFiles.push({ name: f.name, content });
      else empty.push(f.name);
    } catch (err) {
      notes.push(`Failed to read ${f.name}: ${err.message}`);
    }
  }
  if (empty.length) notes.push("Skipped (empty): " + empty.join(", "));

  renderUploadedFiles();
  if (notes.length) alert(notes.join("\n"));
  uploadInput.value = "";
});

// ---------- top words tab ----------
let topWordsLoaded = false;
async function loadTopWords() {
  if (topWordsLoaded) return;
  try {
    const resp = await fetch("/top-words?k=30");
    const data = await resp.json();
    const spamList = document.getElementById("global-spam-list");
    const hamList = document.getElementById("global-ham-list");
    spamList.innerHTML = data.spam.map((w) =>
      `<li><span>${escapeHtml(w.word)}</span></li>`).join("");
    hamList.innerHTML = data.ham.map((w) =>
      `<li><span>${escapeHtml(w.word)}</span></li>`).join("");
    topWordsLoaded = true;
  } catch (e) {
    console.error("top-words failed", e);
  }
}

// ---------- history ----------
const HISTORY_KEY = "spam-history-v1";
function saveHistory(entry) {
  let arr = [];
  try { arr = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch {}
  arr.unshift({
    at: Date.now(),
    text: entry.text,
    verdict: entry.verdict,
    p_spam: entry.p_spam,
    threshold: entry.threshold,
  });
  arr = arr.slice(0, 50);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(arr));
}
function renderHistory() {
  let arr = [];
  try { arr = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch {}
  const list = document.getElementById("history-list");
  if (!arr.length) {
    list.innerHTML = `<li style="color:var(--muted)">No history yet — classify some emails.</li>`;
    return;
  }
  list.innerHTML = arr.map((h, i) => `
    <li data-idx="${i}">
      <span class="h-verdict ${h.verdict.toLowerCase()}">${h.verdict}</span>
      <span class="h-prob">${h.p_spam.toFixed(3)}</span>
      <span class="h-text">${escapeHtml(h.text)}</span>
    </li>`).join("");
  list.querySelectorAll("li[data-idx]").forEach((li) => {
    li.addEventListener("click", () => {
      const idx = parseInt(li.dataset.idx, 10);
      const h = arr[idx];
      document.querySelector('.tab[data-tab="classify"]').click();
      emailEl.value = h.text;
      thresholdEl.value = h.threshold;
      updateThresholdDisplay();
      classify();
    });
  });
}
document.getElementById("clear-history-btn").addEventListener("click", () => {
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});

// ---------- helpers ----------
function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}
