const emailEl = document.getElementById("email");
const thresholdEl = document.getElementById("threshold");
const thresholdValueEl = document.getElementById("threshold-value");
const btnEl = document.getElementById("classify-btn");
const resultEl = document.getElementById("result");
const verdictEl = document.getElementById("verdict");
const pSpamEl = document.getElementById("p-spam");
const pHamEl = document.getElementById("p-ham");
const barSpamEl = document.getElementById("bar-spam");
const barHamEl = document.getElementById("bar-ham");

function updateThresholdDisplay() {
  thresholdValueEl.textContent = Number(thresholdEl.value).toFixed(2);
}

thresholdEl.addEventListener("input", updateThresholdDisplay);
updateThresholdDisplay();

document.querySelectorAll(".example").forEach((btn) => {
  btn.addEventListener("click", () => {
    emailEl.value = btn.textContent.trim();
    emailEl.focus();
  });
});

async function classify() {
  const text = emailEl.value.trim();
  if (!text) {
    verdictEl.textContent = "Paste an email body first.";
    verdictEl.className = "verdict";
    resultEl.classList.remove("hidden");
    return;
  }

  btnEl.disabled = true;
  btnEl.textContent = "Classifying...";
  try {
    const resp = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        threshold: parseFloat(thresholdEl.value),
      }),
    });
    const data = await resp.json();

    if (!resp.ok) {
      verdictEl.textContent = data.message || "Something went wrong.";
      verdictEl.className = "verdict";
      resultEl.classList.remove("hidden");
      return;
    }

    const isSpam = data.verdict === "SPAM";
    verdictEl.className = "verdict " + (isSpam ? "spam" : "ham");
    verdictEl.innerHTML =
      `${data.verdict}` +
      `<small>P(spam) = ${data.p_spam.toFixed(4)} &middot; ` +
      `threshold = ${data.threshold.toFixed(2)}</small>`;

    pSpamEl.textContent = data.p_spam.toFixed(4);
    pHamEl.textContent = data.p_ham.toFixed(4);
    barSpamEl.style.width = (data.p_spam * 100).toFixed(1) + "%";
    barHamEl.style.width = (data.p_ham * 100).toFixed(1) + "%";

    resultEl.classList.remove("hidden");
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
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    classify();
  }
});
