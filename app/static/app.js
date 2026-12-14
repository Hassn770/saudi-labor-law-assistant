document.documentElement.classList.add("js");

const $ = (s) => document.querySelector(s);
const form = $("#ask"), q = $("#q"), send = $("#send");
const answerEl = $("#answer"), sourcesEl = $("#sources"), sideCount = $("#side-count");
const faqHTML = answerEl.innerHTML;
let info = null, savedToc = "";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (n) => Number(n).toLocaleString("en-US");
const artNo = (label) => label.replace(/^المادة\s*/, "").replace(/[()]/g, "").trim();
const cssId = (id) => btoa(unescape(encodeURIComponent(id))).replace(/[^a-z0-9]/gi, "");
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

const STATUS = {
  amended: "النص بعد آخر تعديل",
  amended_partial: "عليها تعديلات جزئية",
  added: "مادة مُضافة",
};

const DOC_ICON = `<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M6 3h9l4 4v14H6z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M9 12h7M9 16h5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>`;

/* ---------- Corpus info ---------- */
async function loadInfo() {
  try {
    info = await fetch("/api/info").then((r) => r.json());
  } catch {
    info = { ready: false, laws: [], articles: 0, index: [] };
  }
  $("#corpus").textContent = info.ready
    ? `${info.laws.join("، ")} · ${num(info.articles)} مادة`
    : "إجابات من نص المادة";
  if (info.ready) {
    $("#ask-scope").textContent = info.laws.join("، ");
    $("#lede-count").textContent = num(info.articles); // always the real count of articles in force
  }
  renderToc();
  renderLaws();
}

function renderToc() {
  const toc = $("#toc");
  sideCount.textContent = info.ready ? "الفهرس" : "";
  toc.innerHTML = !info.ready
    ? `<p class="empty">لم يُفهرس أي نظام بعد. ضع ملف النظام في مجلد <code>data/raw</code> وشغّل أمر الفهرسة الموضّح في ملف README.</p>
       <div class="empty-art" aria-hidden="true"><span></span><span></span><span></span><span></span></div>`
    : info.index.map((law) => `
      <div class="law-name">${esc(law.law)}</div>
      <ul>${law.sections.map((s) => `<li><span>${esc(s.title || "أحكام عامة")}</span><span>${num(s.count)} مادة</span></li>`).join("")}</ul>`).join("");
  savedToc = sourcesEl.innerHTML;
}

function renderLaws() {
  $("#laws-list").innerHTML = info.ready
    ? info.index.map((l) => `<div class="card law-card"><span class="ic">${DOC_ICON}</span><div>
        <div class="t">${esc(l.law)}</div>
        <div class="m">${num(l.sections.reduce((n, s) => n + s.count, 0))} مادة</div></div></div>`).join("")
    : `<div class="card law-card soon"><span class="ic">${DOC_ICON}</span><div><div class="t">نظام العمل</div><div class="m">قيد الإضافة</div></div></div>`;
}

/* ---------- Ask ---------- */
function showSearching() {
  const n = info?.articles ? `${num(info.articles)} مادة` : "المواد";
  answerEl.innerHTML = `<div class="card searching"><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span>يبحث في ${n}، ثم يصوغ الإجابة من نصوصها</div>`;
}

function render(data) {
  const cited = new Set(data.sources.map((s) => s.id));
  const all = [...data.sources, ...(data.retrieved || []).filter((r) => !cited.has(r.id))];

  answerEl.innerHTML = `
    <div class="card answer-card">
      <p class="verdict ${data.found && !data.unverified ? "" : "none"}">${
        data.unverified ? "راجع نص المواد" : data.found ? "الإجابة من نص النظام" : "لا تغطي المواد المتاحة هذا السؤال"}</p>
      <p class="answer-text">${esc(data.answer)}</p>
      ${data.sources.length ? `<div class="cites">${data.sources.map((s) => `
        <button type="button" class="cite" data-id="${esc(s.id)}" aria-pressed="false">
          <span>المادة</span><b>${esc(artNo(s.label))}</b><span>${esc(s.law)}</span>
        </button>`).join("")}</div>` : ""}
      <div class="answer-foot">
        <p class="ai-note">
          <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 3l1.8 4.9L19 9.7l-4.6 2.6L13 18l-1-5.6L7 9.7l5-1.8z" fill="currentColor"/></svg>
          <span>تمت الإجابة بواسطة الذكاء الاصطناعي بالاستناد إلى نصوص النظام، وقد تحتمل الخطأ. تحقق من المادة قبل الاعتماد عليها.</span>
        </p>
        <button type="button" class="again">سؤال جديد</button>
      </div>
    </div>`;

  sideCount.textContent = all.length ? `${num(data.sources.length)} / ${num(all.length)} مُستشهَد بها` : "";
  sourcesEl.innerHTML = all.length ? all.map((a) => `
    <article class="article ${cited.has(a.id) ? "cited" : "dim"}" id="a-${cssId(a.id)}">
      <div class="article-head">
        <span class="article-no">${esc(artNo(a.label))}</span>
        <span class="article-law">${esc(a.law)}${a.section ? " · " + esc(a.section) : ""}</span>
        ${cited.has(a.id) ? `<span class="tag">مُستشهَد بها</span>` : ""}
        ${STATUS[a.status] ? `<span class="status ${a.status}">${STATUS[a.status]}</span>` : ""}
      </div>
      <p class="article-body">${esc(a.text)}</p>
    </article>`).join("") : savedToc;
}

function showError(msg) {
  answerEl.innerHTML = `<div class="card answer-card"><p class="err">${esc(msg)}</p><button type="button" class="again">رجوع</button></div>`;
}

function reset() {
  answerEl.innerHTML = faqHTML;
  sourcesEl.innerHTML = savedToc;
  sideCount.textContent = info?.ready ? "الفهرس" : "";
  q.value = ""; q.style.height = ""; syncSend(); q.focus();
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = q.value.trim();
  if (question.length < 3 || busy) return;
  busy = true;
  send.disabled = true;
  send.classList.add("busy");
  showSearching();
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "تعذّر الحصول على إجابة");
    render(data);
    answerEl.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "nearest" });
  } catch (err) {
    showError(err.message);
  } finally {
    busy = false;
    send.classList.remove("busy");
    syncSend();
  }
});

answerEl.addEventListener("click", (e) => {
  const ex = e.target.closest("#examples button");
  if (ex) { q.value = ex.textContent; syncSend(); form.requestSubmit(); return; }
  if (e.target.closest(".again")) { reset(); return; }
  const c = e.target.closest(".cite");
  if (c) {
    document.querySelectorAll(".cite").forEach((b) => b.setAttribute("aria-pressed", b === c));
    const el = document.getElementById("a-" + cssId(c.dataset.id));
    if (el) {
      el.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "nearest" });
      el.classList.add("flash");
      setTimeout(() => el.classList.remove("flash"), 1400);
    }
  }
});

q.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
let busy = false;
const syncSend = () => { send.disabled = busy || q.value.trim().length < 3; };
q.addEventListener("input", () => { q.style.height = "auto"; q.style.height = q.scrollHeight + "px"; syncSend(); });

/* "اطرح سؤالك" links: go to the top so the headline and the whole box show, then focus the box */
document.querySelectorAll('a[href="#q"]').forEach((a) => a.addEventListener("click", (e) => {
  e.preventDefault();
  q.focus({ preventScroll: true }); // focus first: focusing during a smooth scroll cancels it
  window.scrollTo({ top: 0, behavior: reduced() ? "auto" : "smooth" });
}));

/* ---------- Reveal on scroll (once) ---------- */
const io = "IntersectionObserver" in window && new IntersectionObserver((entries) => {
  entries.forEach((en) => { if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); } });
}, { threshold: 0.15 });
document.querySelectorAll(".reveal").forEach((el) => (io ? io.observe(el) : el.classList.add("in")));

// Promo video: plays muted while on screen (browsers block autoplay with sound); the button toggles sound.
const promo = document.getElementById("promo-video");
const promoBtn = document.getElementById("promo-sound");
if (promo && promoBtn) {
  const setSound = (on) => {
    promo.muted = !on;
    promoBtn.setAttribute("aria-pressed", String(on));
    const label = on ? "اكتم الصوت" : "شغّل الصوت";
    promoBtn.setAttribute("aria-label", label);
    promoBtn.title = label;
    document.getElementById("promo-sound-x").toggleAttribute("hidden", on);
    document.getElementById("promo-sound-w").toggleAttribute("hidden", !on);
  };
  promoBtn.addEventListener("click", () => {
    const on = promo.muted;
    if (on) { promo.currentTime = 0; promo.play().catch(() => {}); }
    setSound(on);
  });
  if (reduced()) {
    promo.controls = true; // no autoplay: the visitor starts it
  } else if ("IntersectionObserver" in window) {
    new IntersectionObserver(([en]) => {
      if (en.isIntersecting) promo.play().catch(() => {});
      else promo.pause();
    }, { threshold: 0.4 }).observe(promo);
  }
}

loadInfo();
