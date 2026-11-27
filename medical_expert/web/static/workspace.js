"use strict";

const byId = id => document.getElementById(id);
const numberFormat = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 2});
const scoreFormat = new Intl.NumberFormat("vi-VN", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1});
const mathFormat = new Intl.NumberFormat("vi-VN", {minimumFractionDigits: 3, maximumFractionDigits: 3});
const collator = new Intl.Collator("vi-VN", {numeric: true, sensitivity: "base"});

const factLabels = {
    age_at_least_55: "Tuổi từ 55 trở lên",
    chol_elevated: "Cholesterol tăng theo quy tắc Cleveland (180–220)",
    age_at_least_35: "Tuổi từ 35 trở lên",
    bmi_elevated: "BMI tăng theo quy tắc Pima (25–32)",
};

const DATASET_FACT_SPECS = {
    cleveland: {
        age: [{key: "age_at_least_55", kind: "at_least", bounds: 55, label: "Tuổi ≥ 55"}],
        chol: [{key: "chol_elevated", kind: "ramp", bounds: [180, 220], label: "Cholesterol mờ 180–220"}],
    },
    pima: {
        age: [{key: "age_at_least_35", kind: "at_least", bounds: 35, label: "Tuổi ≥ 35"}],
        bmi: [{key: "bmi_elevated", kind: "ramp", bounds: [25, 32], label: "BMI mờ 25–32"}],
    },
    ilpd: {},
    ckd: {},
};

const DEMO_PRESETS = [
    {id: "c1", num: "01", title: "Hợp lệ", disease: "heart", diseaseLabel: "Tim mạch",
     inputs: {age: 60, bp: 135, chol: 230},
     summary: "Khớp luật đích và luật phụ (μ = 100%, CF 35%)"},
    {id: "c2", num: "02", title: "Thiếu cholesterol", disease: "heart", diseaseLabel: "Tim mạch",
     inputs: {age: 60, bp: 135, chol: null},
     summary: "Gửi null · ML điền trung vị, luật bỏ qua"},
    {id: "c3", num: "03", title: "Mờ một phần", disease: "heart", diseaseLabel: "Tim mạch",
     inputs: {age: 60, bp: 135, chol: 200},
     summary: "Cholesterol = 200 (μ = 50% → CF hiệu lực 17,5%)"},
    {id: "c4", num: "04", title: "BMI mờ đầy đủ", disease: "diabetes", diseaseLabel: "Tiểu đường",
     inputs: {glucose: 175, bmi: 33, age: 45},
     summary: "BMI 33 đạt μ = 100% (1 luật liên tục, không gộp trùng)"},
    {id: "c5", num: "05", title: "ML thấp + luật nhẹ", disease: "diabetes", diseaseLabel: "Tiểu đường",
     inputs: {glucose: 90, bmi: 26, age: 45},
     summary: "ML 14,3% · luật mờ nhẹ (μ = 14,3%) không phủ quyết ML"},
    {id: "c6", num: "06", title: "Ngoài miền nhập", disease: "heart", diseaseLabel: "Tim mạch",
     inputs: {age: 60, bp: 135, chol: 900},
     summary: "Cholesterol = 900 · báo lỗi ngay dưới ô nhập"},
];

const DATASET_INPUT_NOTES = {
    pima: "Đơn vị cột glucose 2 giờ OGTT trong tập Pima nguồn chưa được xác minh.",
    ilpd: "Đơn vị nguồn của bilirubin và albumin trong tập ILPD chưa được xác minh; nhóm này chỉ dùng ML.",
    ckd: "Huyết áp trong tập CKD chưa rõ tâm thu hay tâm trương nên chỉ dùng cho ML, không đưa vào hệ luật.",
};

const FIELD_UNITS = {
    cleveland: {age: "", bp: "mmHg", chol: "mg/dL"},
    pima: {glucose: "", bmi: "kg/m²", age: ""},
    ilpd: {bilirubin: "", albumin: "", age: ""},
    ckd: {creatinine: "mg/dL", bp: "mmHg", age: ""},
};

const DISEASE_ICON_PATHS = {
    heart: ["M12 20.5s-7-4.6-9.1-8.5C1.4 9.1 2.9 5.5 6.4 5.5c2 0 3.4 1.1 4.1 2.3.7-1.2 2.1-2.3 4.1-2.3 3.5 0 5 3.6 3.5 6.5C19 15.9 12 20.5 12 20.5Z", "M6.5 12h2.3l1.4-2.5 2.1 4.6 1.5-2.1h3.7"],
    diabetes: ["M12 3.2C9 7.4 6 10.6 6 14a6 6 0 1 0 12 0c0-3.4-3-6.6-6-10.8Z", "M9.5 14.2a2.5 2.5 0 0 0 2.5 2.3"],
    liver: ["M4.5 14.5c0-4.4 3.4-7.5 8.2-7.5h4.8c1.1 0 2 .9 2 2 0 3.7-2.6 6.8-6.4 7.5l-4.2.8c-2.6.5-4.4-.8-4.4-2.8Z", "M12.5 7v5.2l-3.4 2.1"],
    kidney: ["M9.2 5.2c-2.9 0-5 2.4-5 5.8 0 3.6 2 6.8 4.8 6.8 1.5 0 2.2-1 2.2-2.2 0-1.1-.7-1.8-.7-3.1 0-1.3.7-2 .7-3.1 0-2.5-.8-4.2-2-4.2Z", "M14.8 5.2c2.9 0 5 2.4 5 5.8 0 3.6-2 6.8-4.8 6.8-1.5 0-2.2-1-2.2-2.2 0-1.1.7-1.8.7-3.1 0-1.3-.7-2-.7-3.1 0-2.5.8-4.2 2-4.2Z"],
};

const METRIC_LABELS = {
    f1: "F1 ± std (%)",
    roc_auc: "ROC-AUC (%)",
    accuracy: "Accuracy (%)",
    precision: "Precision (%)",
    recall: "Recall (%)",
};

const VALID_VIEWS = ["home", "knowledge", "workspace", "models", "experts", "assistant", "history"];
const DATASET_VIEWS = new Set(["workspace", "models"]);
const VIEW_TITLES = {
    home: "Trang chủ",
    knowledge: "Kiến thức",
    workspace: "Suy luận",
    models: "Thực nghiệm",
    experts: "Chuyên gia & lịch",
    assistant: "Trợ lý",
    history: "Lịch sử",
};
const VIEW_HEADING_IDS = {
    home: "homeTitle",
    knowledge: "knowledgeTitle",
    workspace: "workspaceTitle",
    models: "modelsTitle",
    experts: "expertsTitle",
    assistant: "assistantTitle",
    history: "historyTitle",
};

let diseases = {};
let currentDisease = "heart";
let currentView = "home";
let showAllViews = false;
let selection = 0;
let inputRevision = 0;
let diagnosisRequest = 0;
let historyRequest = 0;
let currentModelData = null;
let currentChartMetric = "f1";
let currentTreeFilter = "all";
let activePresetId = null;
let pendingSamplePresetId = null;
let liveAutoRun = false;
let liveDebounceTimer = null;
let toastTimer = null;
let errorAnnounceTimer = null;
let announcedErrorField = null;
let whyExpanded = false;
let lastCopyMessage = "";
const copyTimers = new WeakMap();
let supportsDisplayTransition;

let expertsCatalog = [];
let expertsLoaded = false;
let expertsLoading = false;
let expertsRequest = 0;
let slotsRequest = 0;
let lookupRequest = 0;
let selectedExpertId = null;
let currentExpertSlots = [];
let pendingSlot = null;
let bookingInFlight = false;
let hasConfirmedBooking = false;
let expertsSlotsDirty = false;

function make(tag, text, className) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (className) el.className = className;
    return el;
}

function makeSvg(tag, attrs) {
    if (typeof document.createElementNS !== "function") return null;
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    }
    return el;
}

function makeIconSvg(paths) {
    const svg = makeSvg("svg", {viewBox: "0 0 24 24", width: 20, height: 20, fill: "none", stroke: "currentColor", "stroke-width": 1.9, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true"});
    if (!svg) return make("span");
    for (const d of paths) svg.append(makeSvg("path", {d}));
    return svg;
}

function prefersReducedMotion() {
    return typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
}

async function fetchJson(url, options) {
    const response = await fetch(url, options);
    let data = {};
    try {
        data = await response.json();
    } catch {}
    if (!response.ok) {
        const error = new Error("Yêu cầu chưa hoàn tất.");
        error.status = response.status;
        error.fields = data?.errors;
        throw error;
    }
    return data;
}

/* ===== Theme Toggle (follows dark-mode-toggle two-state protocol) ===== */
function getSystemScheme() {
    if (typeof window === "undefined" || !window.matchMedia) return "light";
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getStoredScheme() {
    try {
        const val = localStorage.getItem("color-scheme");
        return val === "light" || val === "dark" ? val : null;
    } catch {
        return null;
    }
}

function applySchemeMeta(scheme) {
    const meta = document.querySelector?.('meta[name="color-scheme"]');
    if (meta) meta.content = scheme || "light dark";
}

function initThemeToggle() {
    const btn = byId("themeToggle");
    if (!btn) return;
    btn.addEventListener("click", () => {
        const system = getSystemScheme();
        const stored = getStoredScheme();
        const rendered = stored || system;
        const target = rendered === "dark" ? "light" : "dark";
        if (target === system) {
            try { localStorage.removeItem("color-scheme"); } catch {}
            applySchemeMeta(null);
        } else {
            try { localStorage.setItem("color-scheme", target); } catch {}
            applySchemeMeta(target);
        }
    });
    if (typeof window !== "undefined") {
        window.addEventListener("storage", event => {
            if (event.key === "color-scheme") applySchemeMeta(getStoredScheme());
        });
    }
}

/* ===== Discrete Display Probe, Toast & Popover Exit Helpers ===== */
function canTransitionDisplay() {
    if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
    if (typeof window === "undefined" || !window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
        return false;
    }
    const probe = document.createElement("div");
    probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
    document.body.appendChild(probe);
    window.getComputedStyle(probe).display;
    probe.style.display = "none";
    supportsDisplayTransition = window.getComputedStyle(probe).display === "block";
    probe.remove();
    return supportsDisplayTransition;
}

function supportsTopLayerExit() {
    return typeof window !== "undefined" && Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

async function closeTopLayer(element, nativePopover) {
    if (!supportsTopLayerExit()) {
        element.setAttribute("data-closing", "");
        const animations = element.getAnimations?.({subtree: true}) || [];
        if (animations.length > 0) {
            await Promise.race([
                Promise.allSettled(animations.map(a => a.finished)),
                new Promise(resolve => setTimeout(resolve, 600)),
            ]);
        }
        if (!element.hasAttribute("data-closing")) return;
        element.removeAttribute("data-closing");
    }
    if (nativePopover && typeof element.hidePopover === "function") {
        element.hidePopover();
    } else {
        element.classList.remove("is-open");
    }
}

async function hideToastElement(el) {
    if (canTransitionDisplay()) {
        el.hidden = true;
        return;
    }
    el.setAttribute("data-closing", "");
    const animations = el.getAnimations?.() || [];
    if (animations.length > 0) {
        await Promise.race([
            Promise.allSettled(animations.map(a => a.finished)),
            new Promise(resolve => setTimeout(resolve, 600)),
        ]);
    }
    if (el.hasAttribute("data-closing")) {
        el.removeAttribute("data-closing");
        el.hidden = true;
    }
}

function showToast(message) {
    const el = byId("toastNotice");
    if (!el) return;
    clearTimeout(toastTimer);
    el.removeAttribute("data-closing");
    el.textContent = message;
    el.hidden = false;
    toastTimer = setTimeout(() => hideToastElement(el), 2400);
}

function hasNativePopoverSupport() {
    return typeof HTMLElement !== "undefined" && Object.hasOwn(HTMLElement.prototype, "popover");
}

function hidePopoverElement(popover) {
    if (!popover) return;
    if (hasNativePopoverSupport() && typeof popover.hidePopover === "function") {
        try {
            if (popover.matches?.(":popover-open")) popover.hidePopover();
        } catch {}
    } else if (popover.classList?.contains("is-open")) {
        closeTopLayer(popover, false);
    }
}

function initPopovers() {
    const nativePopover = hasNativePopoverSupport();
    const closePairs = [
        {popoverId: "glossaryPopover", triggerId: "glossaryTrigger", closeId: "glossaryClose"},
        {popoverId: "presetPickerPopover", triggerId: "presetPickerBtn", closeId: "presetPickerClose"},
    ];

    for (const {popoverId, triggerId, closeId} of closePairs) {
        const popover = byId(popoverId);
        const trigger = byId(triggerId);
        const closeBtn = byId(closeId);
        closeBtn?.addEventListener("click", () => {
            closeTopLayer(popover, nativePopover);
            trigger?.focus();
        });
    }

    if (nativePopover) return;

    const allPopovers = [...(document.querySelectorAll?.("[popover]") || [])];
    for (const el of allPopovers) el.removeAttribute("popover");
    let lastTrigger = null;

    const closeAll = () => {
        for (const el of allPopovers) {
            if (el.classList.contains("is-open")) closeTopLayer(el, false);
        }
    };

    document.addEventListener("click", event => {
        const trigger = event.target.closest?.("button[popovertarget]");
        if (trigger) {
            const target = byId(trigger.getAttribute("popovertarget"));
            if (!target) return;
            const wasOpen = target.classList.contains("is-open");
            closeAll();
            if (!wasOpen) {
                target.classList.add("is-open");
                lastTrigger = trigger;
            }
            return;
        }
        if (!event.target.closest?.(".glossary-popover, .info-popover, .preset-popover")) {
            closeAll();
        }
    });

    document.addEventListener("keydown", event => {
        if (event.key === "Escape") {
            const openOne = allPopovers.find(el => el.classList.contains("is-open"));
            if (openOne) {
                closeAll();
                lastTrigger?.focus();
            }
        }
    });
}

/* ===== Copy Button (follows copy-button guide with Invoker Commands + fallback) ===== */
function legacyCopy(text) {
    const field = Object.assign(document.createElement("textarea"), {value: text});
    field.setAttribute("readonly", "");
    field.style.cssText = "position:fixed;inset-block-start:0;opacity:0";
    document.body.append(field);
    field.select();
    try { return document.execCommand("copy"); } catch { return false; } finally { field.remove(); }
}

function reportCopy(button, ok) {
    const tip = button.nextElementSibling;
    clearTimeout(copyTimers.get(button));
    button.removeAttribute("data-copied");
    button.removeAttribute("data-failed");
    let message = ok ? "Đã chép" : "Chép lỗi";
    if (message === lastCopyMessage) message += "\u00A0";
    lastCopyMessage = message;
    if (tip) tip.textContent = "";
    void button.offsetWidth;
    button.setAttribute(ok ? "data-copied" : "data-failed", "");
    if (tip) requestAnimationFrame(() => { tip.textContent = message; });
    copyTimers.set(button, setTimeout(() => {
        button.removeAttribute("data-copied");
        button.removeAttribute("data-failed");
        if (tip) tip.textContent = "";
    }, 2000));
}

async function copyTargetText(button, target) {
    const text = (target.innerText || target.textContent || "").trim();
    if (!text) return;
    try {
        if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(text);
        } else if (!legacyCopy(text)) {
            throw new Error("Copy failed");
        }
        reportCopy(button, true);
    } catch {
        if (legacyCopy(text)) reportCopy(button, true);
        else reportCopy(button, false);
    }
}

function initCopyCommands() {
    document.addEventListener("command", event => {
        if (event.command === "--copy" && event.source && event.target) {
            copyTargetText(event.source, event.target);
        }
    }, true);

    if (typeof window !== "undefined" && !("CommandEvent" in window)) {
        document.addEventListener("click", event => {
            if (event.defaultPrevented) return;
            const btn = event.target.closest?.('button[command="--copy"]');
            if (!btn) return;
            const target = byId(btn.getAttribute("commandfor"));
            if (target) copyTargetText(btn, target);
        });
    }
}

/* ===== View Navigation with Safe Same-Document Transitions ===== */
const VIEW_POPOVERS = {
    workspace: ["presetPickerPopover", "inputInfoPopover", "supportScoreInfo"],
    models: ["modelsInfoPopover", "treeInfoPopover"],
    history: ["historyInfoPopover"],
};

function normalizeView(view) {
    return VALID_VIEWS.includes(view) ? view : "home";
}

function resolveHashTarget(rawHash) {
    const cleaned = String(rawHash || "").replace(/^#/, "");
    if (!cleaned) return {view: "home", anchorId: null};
    if (cleaned === "mainContent") return {view: null, anchorId: "mainContent"};
    if (VALID_VIEWS.includes(cleaned)) return {view: cleaned, anchorId: null};
    const targetEl = byId(cleaned);
    const owningView = targetEl?.closest?.(".view-section")?.dataset?.view;
    if (owningView && VALID_VIEWS.includes(owningView)) {
        return {view: owningView, anchorId: cleaned};
    }
    return {view: "home", anchorId: null};
}

function focusMainContent() {
    const headingId = showAllViews ? VIEW_HEADING_IDS.home : VIEW_HEADING_IDS[currentView];
    const target = byId(headingId) || byId("mainContent");
    target?.focus?.({preventScroll: false});
}

function closeViewPopovers(targetView, allMode) {
    if (allMode) return;
    for (const [ownerView, ids] of Object.entries(VIEW_POPOVERS)) {
        if (ownerView !== targetView) {
            for (const id of ids) hidePopoverElement(byId(id));
        }
    }
}

function applyViewLayout(view, allMode) {
    const targetView = normalizeView(view);
    currentView = targetView;
    showAllViews = Boolean(allMode);
    closeViewPopovers(targetView, showAllViews);
    if (!showAllViews && targetView !== "workspace") {
        pendingSamplePresetId = null;
    }
    const sections = document.querySelectorAll?.(".view-section") || [];
    for (const sec of sections) {
        const secView = sec.dataset?.view;
        sec.hidden = !showAllViews && secView !== targetView;
        sec.classList?.toggle("is-single", !showAllViews && secView === targetView);
    }
    const datasetContext = byId("datasetContext");
    if (datasetContext) {
        datasetContext.hidden = !showAllViews && !DATASET_VIEWS.has(targetView);
    }
    for (const link of document.querySelectorAll?.("[data-view-link]") || []) {
        const nav = link.closest?.(".view-nav");
        if (nav) {
            if (!showAllViews && link.dataset?.viewLink === targetView) {
                link.setAttribute("aria-current", "page");
                if (typeof nav.scrollWidth === "number" && nav.scrollWidth > nav.clientWidth) {
                    const left = (link.offsetLeft || 0) - 8;
                    const right = left + (link.offsetWidth || 0) + 16;
                    if (left < nav.scrollLeft) nav.scrollLeft = Math.max(0, left);
                    else if (right > nav.scrollLeft + nav.clientWidth) nav.scrollLeft = right - nav.clientWidth;
                }
            } else {
                link.removeAttribute("aria-current");
            }
        }
    }
    const allBtn = byId("viewAllToggle");
    if (allBtn) allBtn.setAttribute("aria-pressed", String(showAllViews));
    if (typeof document !== "undefined") {
        const pageLabel = showAllViews ? "Toàn trang" : (VIEW_TITLES[targetView] || "Trang chủ");
        document.title = pageLabel + " · Hệ chuyên gia y khoa";
    }
    if (showAllViews || targetView === "experts") {
        if (byId("expertList") && !expertsLoaded && !expertsLoading) {
            loadExperts();
        } else if (expertsSlotsDirty && expertsLoaded && selectedExpertId != null && !bookingInFlight) {
            expertsSlotsDirty = false;
            loadExpertSlots(selectedExpertId, {preserveStatus: true});
        }
    }
    if (showAllViews || targetView === "assistant") {
        globalThis.MedicalAssistant?.onViewActivated?.();
    }
}

function runViewTransition(host, update, onDone) {
    if (!prefersReducedMotion() && host && typeof host.startViewTransition === "function") {
        try {
            const transition = host.startViewTransition(update);
            transition.ready?.catch?.(() => {});
            transition.finished?.catch?.(() => {}).finally(() => onDone?.());
            return;
        } catch {}
    }
    update();
    onDone?.();
}

function switchView(view, {allMode = false, focusHeading = false, updateHash = true, onDone = null} = {}) {
    const targetView = normalizeView(view);
    const update = () => {
        applyViewLayout(targetView, allMode);
        if (!allMode && typeof window !== "undefined") {
            window.scrollTo?.(0, 0);
        }
    };
    const focusTarget = () => {
        if (focusHeading) {
            byId(VIEW_HEADING_IDS[targetView])?.focus?.({preventScroll: !allMode});
        }
        onDone?.();
    };

    runViewTransition(document, update, focusTarget);
    if (updateHash && typeof window !== "undefined" && !allMode) {
        const nextHash = "#" + targetView;
        if (window.location?.hash !== nextHash) {
            if (window.history?.pushState) {
                window.history.pushState({view: targetView}, "", nextHash);
            } else if (window.history?.replaceState) {
                window.history.replaceState(null, "", nextHash);
            }
        }
    }
}

function navigateToHash(rawHash, {focusHeading = true} = {}) {
    const resolved = resolveHashTarget(rawHash);
    if (resolved.view === null) {
        focusMainContent();
        return;
    }
    const targetHash = "#" + (resolved.anchorId || resolved.view);
    const update = () => {
        applyViewLayout(resolved.view, false);
        if (resolved.anchorId) {
            const anchorEl = byId(resolved.anchorId);
            const hiddenCard = anchorEl?.closest?.(".v2-fig-card");
            if (hiddenCard && hiddenCard.hidden) applyV2ExperimentFilter("all");
            anchorEl?.scrollIntoView?.({block: "start"});
        } else if (typeof window !== "undefined") {
            window.scrollTo?.(0, 0);
        }
    };
    const focusTarget = () => {
        if (!focusHeading) return;
        if (resolved.anchorId) {
            const anchorEl = byId(resolved.anchorId);
            const heading = anchorEl?.querySelector?.("h2, h3, h4") || byId(VIEW_HEADING_IDS[resolved.view]);
            if (heading) {
                if (!heading.hasAttribute?.("tabindex")) heading.setAttribute?.("tabindex", "-1");
                heading.focus?.({preventScroll: true});
            }
        } else {
            byId(VIEW_HEADING_IDS[resolved.view])?.focus?.({preventScroll: true});
        }
    };
    runViewTransition(document, update, focusTarget);
    if (typeof window !== "undefined" && window.location?.hash !== targetHash) {
        if (window.history?.pushState) {
            window.history.pushState({view: resolved.view, anchorId: resolved.anchorId}, "", targetHash);
        } else if (window.history?.replaceState) {
            window.history.replaceState(null, "", targetHash);
        }
    }
}

function syncFromHash() {
    const rawHash = typeof window !== "undefined" ? (window.location?.hash || "") : "";
    const resolved = resolveHashTarget(rawHash);
    if (resolved.view === null) {
        focusMainContent();
        return;
    }
    applyViewLayout(resolved.view, false);
    if (resolved.anchorId) {
        const anchorEl = byId(resolved.anchorId);
        const hiddenCard = anchorEl?.closest?.(".v2-fig-card");
        if (hiddenCard && hiddenCard.hidden) applyV2ExperimentFilter("all");
        anchorEl?.scrollIntoView?.({block: "start"});
    } else if (typeof window !== "undefined") {
        window.scrollTo?.(0, 0);
    }
}

function initNavigation() {
    byId("skipToMain")?.addEventListener("click", event => {
        event.preventDefault();
        focusMainContent();
    });
    for (const link of document.querySelectorAll?.("[data-view-link]") || []) {
        link.addEventListener("click", event => {
            event.preventDefault();
            switchView(link.dataset.viewLink, {allMode: false, focusHeading: true});
        });
    }
    byId("viewAllToggle")?.addEventListener("click", () => {
        switchView(currentView, {allMode: !showAllViews, updateHash: false});
    });
    byId("activeModelPill")?.addEventListener("click", () => {
        switchView("models", {allMode: false, focusHeading: true});
    });
    if (typeof window !== "undefined") {
        window.addEventListener?.("hashchange", syncFromHash);
        window.addEventListener?.("popstate", syncFromHash);
    }
    syncFromHash();
}

/* ===== Fact Curves and Form Labels ===== */
function findFactSpec(dataset, factKey, disease) {
    const groups = disease?.fact_specs || DATASET_FACT_SPECS[dataset];
    if (!groups) return null;
    for (const [feature, specs] of Object.entries(groups)) {
        const hit = specs.find(s => s.key === factKey);
        if (hit) return {...hit, feature};
    }
    return null;
}

// Fallback target-rule conditions matching medical_expert/expert/rules.py;
// when loaded via Flask, /api/diseases provides fact_specs and target_rules directly.
const TARGET_RULE_CONDS = {
    cleveland: [["age_at_least_55", "chol_elevated"]],
    pima: [["age_at_least_35", "bmi_elevated"]],
};
const SHORT_MODEL_NAMES = {
    "Gaussian Naive Bayes": "Gaussian NB",
    "K-Nearest Neighbors": "KNN (k=7)",
    "Logistic Regression": "Logistic Reg.",
    "Decision Tree (ID3)": "Decision Tree",
    "Ensemble Voting": "Ensemble",
};

function previewTargetRules(dataset, values, disease) {
    const factGroups = disease?.fact_specs || DATASET_FACT_SPECS[dataset] || {};
    const ruleConds = disease?.target_rules || TARGET_RULE_CONDS[dataset] || [];
    const facts = {};
    for (const [feature, specs] of Object.entries(factGroups)) {
        for (const spec of specs) {
            const value = values[feature];
            if (value == null || !Number.isFinite(value)) {
                facts[spec.key] = null;
            } else if (spec.kind === "at_least") {
                facts[spec.key] = value >= spec.bounds;
            } else if (spec.kind === "between") {
                facts[spec.key] = value >= spec.bounds[0] && value <= spec.bounds[1];
            } else {
                const [low, high] = spec.bounds;
                facts[spec.key] = Math.min(1, Math.max(0, (value - low) / (high - low))) > 0;
            }
        }
    }
    const outcomes = ruleConds.map(conditions => {
        if (conditions.some(key => facts[key] === false)) return false;
        return conditions.some(key => facts[key] == null) ? null : true;
    });
    return {matched: outcomes.filter(value => value === true).length, pending: outcomes.some(value => value === null)};
}

function updateWaitingPlaceholder() {
    const disease = diseases[currentDisease];
    const form = byId("diagnosisForm");
    if (!disease || !form?.elements) return;
    const values = {};
    const chips = byId("waitInputChips");
    chips?.replaceChildren();
    let filled = 0;
    let invalid = false;

    for (const field of disease.fields) {
        const el = form.elements.namedItem("inputs." + field.key);
        if (!el) continue;
        const raw = el.value;
        const missing = raw === "" && !el.validity?.badInput;
        const number = missing ? null : Number(raw);
        const bad = !missing && (el.validity?.badInput || !Number.isFinite(number) ||
            number < field.min || number > field.max || (field.key === "age" && !Number.isInteger(number)));
        invalid ||= Boolean(bad);
        values[field.key] = missing || bad ? null : number;
        if (!missing && !bad) filled++;
        const label = missing ? "Chưa biết" : bad ? "Không hợp lệ" : numberFormat.format(number);
        chips?.append(make("span", field.key + ": " + label, "bp-chip" + (missing ? " is-missing" : "")));
    }

    byId("waitNodeInputs").textContent = filled + "/" + disease.fields.length + " chỉ số";
    const nodeRules = byId("waitNodeRules");
    const preview = byId("waitRulePreview");
    let matched = 0;
    if (invalid) {
        nodeRules.textContent = "Chưa sẵn sàng";
        preview.textContent = "Kiểm tra chỉ số đầu vào";
    } else if (!disease.has_target_rules) {
        nodeRules.textContent = "Chưa có luật đích";
        preview.textContent = "Chỉ chạy ML · chưa có luật đích";
    } else {
        const state = previewTargetRules(disease.dataset, values, disease);
        matched = state.matched;
        nodeRules.textContent = !matched && state.pending ? "Chờ dữ kiện" : matched + " luật dự khớp";
        preview.textContent = matched ? "Dự kiến " + matched + " luật đích khớp" :
            state.pending ? "Thiếu dữ kiện để xét luật" : "Chưa đạt tiền đề luật đích";
    }
    preview.classList.toggle("is-match", matched > 0);
}

function replayWaitingPulse() {
    if (prefersReducedMotion()) return;
    for (const el of byId("emptyState")?.querySelectorAll?.(".flow-pulse, .bp-arc-sweep, .bp-shimmer") || []) {
        el.style.animation = "none";
        void el.getBoundingClientRect();
        el.style.animation = "";
    }
}

function syncSliderVars(slider, val) {
    const min = Number(slider.min || 0);
    const max = Number(slider.max || 100);
    const clamped = Math.min(max, Math.max(min, Number.isFinite(val) ? val : min));
    slider.value = String(clamped);
    slider.style?.setProperty?.("--attr-min", String(min));
    slider.style?.setProperty?.("--attr-max", String(max));
    slider.style?.setProperty?.("--control-value", String(clamped));
}

function cleanFieldLabel(field) {
    return field.label
        .replace(/\s*\([^)]*chưa (?:xác minh|rõ)[^)]*\)/gi, match => {
            const unitMatch = match.match(/^\s*\((mmHg|mg\/dL|kg\/m²)\s*;/i);
            return unitMatch ? " (" + unitMatch[1] + ")" : "";
        })
        .trim();
}

function getFieldUnit(field, dataset) {
    return FIELD_UNITS[dataset]?.[field.key] || "";
}

function formatFieldGuidance(field, dataset, kind = "range") {
    const minTxt = numberFormat.format(field.min);
    const maxTxt = numberFormat.format(field.max);
    if (field.key === "age") {
        return "Nhập số nguyên từ " + minTxt + " đến " + maxTxt + ".";
    }
    const unit = getFieldUnit(field, dataset);
    const suffix = unit ? " " + unit : "";
    if (kind === "badInput") {
        return "Nhập số hợp lệ từ " + minTxt + " đến " + maxTxt + suffix + ".";
    }
    return "Nhập giá trị từ " + minTxt + " đến " + maxTxt + suffix + ".";
}

function updateInputInfoPopover(disease) {
    const datasetNote = byId("inputInfoDataset");
    if (!datasetNote || !disease) return;
    const text = DATASET_INPUT_NOTES[disease.dataset] || "";
    datasetNote.textContent = text;
    datasetNote.hidden = !text;
}

/* ===== Demo Case Picker (on-demand popover) ===== */
function renderPresets() {
    const list = byId("presetList");
    if (!list) return;
    list.replaceChildren();
    for (const preset of DEMO_PRESETS) {
        const btn = make("button", undefined, "preset-option");
        btn.type = "button";
        btn.dataset.presetId = preset.id;
        btn.setAttribute("aria-pressed", String(activePresetId === preset.id));

        const top = make("span", undefined, "preset-option-top");
        top.append(
            make("span", "Ca " + Number(preset.num) + " · " + preset.title, "preset-option-name"),
            make("span", preset.diseaseLabel, "preset-option-tag")
        );
        btn.append(top, make("span", preset.summary, "preset-option-desc"));
        btn.addEventListener("click", () => applyPreset(preset));
        list.append(btn);
    }
}

function updatePresetHighlight(id) {
    activePresetId = id;
    for (const btn of byId("presetList")?.children || []) {
        btn.setAttribute?.("aria-pressed", String(btn.dataset.presetId === id));
    }
    const nameEl = byId("activePresetName");
    if (nameEl) {
        const hit = DEMO_PRESETS.find(p => p.id === id);
        nameEl.textContent = hit ? ("Ca " + Number(hit.num) + " · " + hit.title) : "Chưa chọn";
        nameEl.classList?.toggle("is-selected", Boolean(hit));
    }
}

function loadSamplePreset(presetId = "c5", {autoRun = false, exitAllMode = false} = {}) {
    const preset = DEMO_PRESETS.find(item => item.id === presetId) || DEMO_PRESETS[0];
    if (!preset) return false;
    const shouldSwitch = (exitAllMode && showAllViews) || (!showAllViews && currentView !== "workspace");
    if (!diseases[preset.disease]) {
        pendingSamplePresetId = preset.id;
        if (shouldSwitch) {
            switchView("workspace", {allMode: false, focusHeading: true});
        } else if (showAllViews) {
            byId("workspaceTitle")?.focus?.({preventScroll: false});
        }
        return false;
    }
    pendingSamplePresetId = null;
    cancelPendingDiagnosis();
    hidePopoverElement(byId("presetPickerPopover"));
    if (preset.disease !== currentDisease) {
        selectDisease(preset.disease, {transition: false});
    }
    if (shouldSwitch) {
        switchView("workspace", {allMode: false, focusHeading: !autoRun});
    } else if (showAllViews && !autoRun) {
        byId("workspaceTitle")?.focus?.({preventScroll: false});
    }
    whyExpanded = false;
    const techDetails = byId("techDetails");
    if (techDetails) techDetails.open = false;
    fillFormInputs(preset.inputs);
    updatePresetHighlight(preset.id);
    if (autoRun) {
        markResultStale();
        byId("diagnosisForm")?.requestSubmit?.();
    } else {
        clearResult();
        replayWaitingPulse();
        showToast("Đã nạp Ca " + Number(preset.num) + " (" + preset.diseaseLabel + ") — sẵn sàng chạy suy luận.");
    }
    return true;
}

function applyPreset(preset) {
    if (!preset) return;
    loadSamplePreset(preset.id, {autoRun: true});
}

function fillFormInputs(values) {
    const form = byId("diagnosisForm");
    const disease = diseases[currentDisease];
    if (!form || !disease) return;
    clearErrors(form);
    for (const field of disease.fields) {
        if (!(field.key in values)) continue;
        const val = values[field.key];
        const numInput = form.elements.namedItem("inputs." + field.key);
        const card = numInput?.closest?.(".field");
        const slider = card?.querySelector?.(".metric-slider");
        const toggle = card?.querySelector?.(".missing-toggle");
        if (!numInput) continue;

        if (val === null || val === undefined || val === "") {
            numInput.value = "";
            numInput.placeholder = "Chưa biết";
            card?.classList?.add("is-missing");
            toggle?.setAttribute?.("aria-pressed", "true");
            if (slider) slider.disabled = true;
        } else {
            numInput.value = String(val);
            numInput.placeholder = "";
            card?.classList?.remove("is-missing");
            toggle?.setAttribute?.("aria-pressed", "false");
            if (slider) {
                slider.disabled = false;
                syncSliderVars(slider, Number(val));
                slider.setAttribute("aria-valuetext", numberFormat.format(Number(val)));
            }
        }
    }
    updateWaitingPlaceholder();
}

/* ===== Disease Selection, Live What-If & Form Rendering ===== */
function scheduleLiveDiagnosis() {
    if (!liveAutoRun) return;
    clearTimeout(liveDebounceTimer);
    liveDebounceTimer = setTimeout(() => {
        const form = byId("diagnosisForm");
        if (form && !form.inert) {
            runDiagnosis({preventDefault() {}, currentTarget: form}, {preserveFocus: true});
        }
    }, 220);
}

function selectDisease(key, {transition = true} = {}) {
    const perform = () => {
        cancelPendingDiagnosis();
        currentDisease = key;
        selection++;
        activePresetId = null;
        whyExpanded = false;
        updatePresetHighlight(null);
        const disease = diseases[key];
        for (const tab of byId("diseaseTabs").children) {
            tab.setAttribute("aria-pressed", String(tab.dataset.disease === key));
        }
        byId("groupName").textContent = disease.name;
        const dataset = disease.dataset.toUpperCase();
        byId("outputDataset").textContent = dataset + (disease.has_target_rules ? " · ML + Hệ luật" : " · Chỉ ML");
        byId("modelDataset").textContent = dataset + " · Kiểm chứng chéo 5-fold";
        updateInputInfoPopover(disease);
        const techDetails = byId("techDetails");
        if (techDetails) techDetails.open = false;
        renderForm(disease);
        byId("emptyState").querySelector(".flow")?.classList.toggle("ml-only", !disease.has_target_rules);
        updateWaitingPlaceholder();
        clearResult();
        replayWaitingPulse();
        loadModelStats(key, selection);
    };

    if (transition) {
        runViewTransition(document, perform);
    } else {
        perform();
    }
}

async function start() {
    initThemeToggle();
    initPopovers();
    initCopyCommands();
    initBookingUI();
    initNavigation();
    initModelTableSorting();
    initChartMetricSwitcher();
    initTreeControls();
    initV2ExperimentControls();

    byId("homeDemoBtn")?.addEventListener("click", () => {
        loadSamplePreset("c5", {autoRun: false, exitAllMode: true});
    });
    byId("knowledgeDemoBtn")?.addEventListener("click", () => {
        loadSamplePreset("c5", {autoRun: false, exitAllMode: true});
    });

    byId("refreshHistoryBtn")?.addEventListener("click", () => {
        loadHistory();
        showToast("Đã làm mới lịch sử từ SQLite.");
    });

    byId("staleRerunBtn")?.addEventListener("click", () => {
        byId("diagnosisForm")?.requestSubmit?.();
    });
    byId("waitRunBtn")?.addEventListener("click", () => {
        byId("diagnosisForm")?.requestSubmit?.();
    });
    byId("waitDemoBtn")?.addEventListener("click", () => {
        const preset = DEMO_PRESETS.find(item => item.id === "c5");
        if (preset) applyPreset(preset);
    });

    byId("liveAutoToggle")?.addEventListener("click", event => {
        liveAutoRun = !liveAutoRun;
        if (!liveAutoRun) clearTimeout(liveDebounceTimer);
        event.currentTarget.setAttribute("aria-pressed", String(liveAutoRun));
        showToast(liveAutoRun
            ? "Đã bật tự chạy khi kéo thanh trượt."
            : "Đã tắt tự chạy khi kéo.");
        if (liveAutoRun) scheduleLiveDiagnosis();
    });

    byId("resetDefaultsBtn")?.addEventListener("click", () => {
        const disease = diseases[currentDisease];
        if (!disease) return;
        cancelPendingDiagnosis();
        const defaults = Object.fromEntries(disease.fields.map(f => [f.key, f.default]));
        fillFormInputs(defaults);
        updatePresetHighlight(null);
        markResultStale();
        showToast("Đã đặt lại chỉ số mặc định.");
        if (liveAutoRun) scheduleLiveDiagnosis();
    });

    document.addEventListener("keydown", event => {
        if (event.target?.closest?.("#assistant")) return;
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && (currentView === "workspace" || showAllViews)) {
            const form = byId("diagnosisForm");
            if (form && !form.inert) {
                event.preventDefault();
                form.requestSubmit?.();
            }
        }
    });

    try {
        diseases = await fetchJson("/api/diseases");
        renderPresets();
        const tabs = byId("diseaseTabs");
        tabs.replaceChildren();
        for (const key of ["heart", "diabetes", "liver", "kidney"]) {
            const disease = diseases[key];
            const tab = make("button", undefined, "disease-tab");
            tab.type = "button";
            tab.dataset.disease = key;
            const iconBox = make("span", undefined, "tab-icon");
            iconBox.append(makeIconSvg(DISEASE_ICON_PATHS[key] || DISEASE_ICON_PATHS.heart));
            const top = make("span", undefined, "tab-top");
            top.append(
                make("span", disease.dataset.toUpperCase(), "tab-code"),
                make("span", disease.has_target_rules ? "ML + Luật" : "Chỉ ML", "tab-mode" + (disease.has_target_rules ? " is-hybrid" : ""))
            );
            const title = make("strong", disease.name.replace(/^Bệnh /, ""));
            tab.append(iconBox, top, title);
            tab.addEventListener("click", () => { if (key !== currentDisease) selectDisease(key); });
            tabs.append(tab);
        }
        const initialDisease = pendingSamplePresetId
            ? (DEMO_PRESETS.find(item => item.id === pendingSamplePresetId)?.disease || currentDisease)
            : currentDisease;
        selectDisease(initialDisease, {transition: false});
        if (pendingSamplePresetId) {
            loadSamplePreset(pendingSamplePresetId, {autoRun: false});
        }
    } catch {
        byId("diagnosisForm").textContent = "Chưa tải được biểu mẫu. Hãy tải lại trang để thử lại.";
        byId("modelStatus").textContent = "Chưa tải được thông tin bộ dữ liệu.";
        const brief = byId("activeModelBrief");
        if (brief) brief.textContent = "Chưa sẵn sàng";
    }
    loadHistory();
    if (byId("expertList") && !expertsLoaded && !expertsLoading) {
        loadExperts();
    }
    globalThis.MedicalAssistant?.init?.();
}

function setSubmitStale(isStale) {
    const submit = byId("diagnosisForm")?.querySelector?.("button[type=submit]");
    if (!submit) return;
    submit.classList?.toggle("is-stale", isStale);
    submit.textContent = isStale ? "Chạy lại suy luận" : "Chạy suy luận";
}

function clearResult() {
    byId("loading").hidden = true;
    byId("resultSection").hidden = true;
    byId("resultSection").classList?.remove("is-stale");
    const stale = byId("staleNotice");
    if (stale) stale.hidden = true;
    setSubmitStale(false);
    byId("emptyState").hidden = false;
}

function cancelPendingDiagnosis() {
    clearTimeout(liveDebounceTimer);
    diagnosisRequest++;
    const form = byId("diagnosisForm");
    if (form) {
        form.inert = false;
        const submit = form.querySelector?.("button[type=submit]");
        if (submit) submit.disabled = false;
    }
    const loading = byId("loading");
    if (loading) loading.hidden = true;
    if (byId("resultSection")?.hidden && byId("emptyState")) {
        byId("emptyState").hidden = false;
    }
}

function markResultStale() {
    inputRevision++;
    const section = byId("resultSection");
    if (section && !section.hidden) {
        section.classList?.add("is-stale");
        const stale = byId("staleNotice");
        if (stale) stale.hidden = false;
        setSubmitStale(true);
    }
}

/* ===== Accessible Inline Field Error Helpers ===== */
function linkFieldError(input, shown) {
    const errorId = input.dataset?.error;
    if (!errorId) return;
    const ids = (input.getAttribute?.("aria-describedby") || "")
        .split(/\s+/)
        .filter(id => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) input.setAttribute?.("aria-describedby", ids.join(" "));
    else input.removeAttribute?.("aria-describedby");
}

function announceFieldError(input, message) {
    const announcer = byId("formErrorAnnouncer");
    if (!announcer) return;
    const label = input.labels?.[0]?.textContent?.trim();
    clearTimeout(errorAnnounceTimer);
    announcer.textContent = "";
    announcedErrorField = input;
    errorAnnounceTimer = setTimeout(() => {
        announcer.textContent = (label ? label + ": " : "") + message;
    }, 500);
}

function setFieldError(input, message, {announce = false} = {}) {
    const errorId = input.dataset?.error;
    const errEl = errorId ? byId(errorId) : null;
    const card = input.closest?.(".field");
    if (errEl) {
        const icon = make("span", "!", "field-error-icon");
        icon.setAttribute?.("role", "img");
        icon.setAttribute?.("aria-label", "Lỗi");
        errEl.replaceChildren(icon, make("span", message));
        errEl.hidden = false;
    }
    input.classList?.add("is-invalid");
    card?.classList?.add("has-error");
    input.setAttribute?.("aria-invalid", "true");
    linkFieldError(input, true);
    if (announce) announceFieldError(input, message);
}

function clearFieldError(input) {
    const errorId = input.dataset?.error;
    const errEl = errorId ? byId(errorId) : null;
    const card = input.closest?.(".field");
    if (errEl) {
        errEl.replaceChildren();
        errEl.hidden = true;
    }
    input.classList?.remove("is-invalid");
    card?.classList?.remove("has-error");
    input.setAttribute?.("aria-invalid", "false");
    linkFieldError(input, false);
    if (announcedErrorField === input) {
        clearTimeout(errorAnnounceTimer);
        const announcer = byId("formErrorAnnouncer");
        if (announcer) announcer.textContent = "";
        announcedErrorField = null;
    }
}

function validateSingleField(input, field, dataset, {announce = false} = {}) {
    if (input.validity?.badInput) {
        setFieldError(input, formatFieldGuidance(field, dataset, "badInput"), {announce});
        return false;
    }
    if (input.value === "") {
        clearFieldError(input);
        return true;
    }
    const num = Number(input.value);
    if (!Number.isFinite(num)) {
        setFieldError(input, formatFieldGuidance(field, dataset, "badInput"), {announce});
        return false;
    }
    if (num < field.min || num > field.max) {
        setFieldError(input, formatFieldGuidance(field, dataset, "range"), {announce});
        return false;
    }
    if (field.key === "age" && !Number.isInteger(num)) {
        setFieldError(input, formatFieldGuidance(field, dataset, "integer"), {announce});
        return false;
    }
    clearFieldError(input);
    return true;
}

function renderForm(disease) {
    const form = byId("diagnosisForm");
    clearTimeout(errorAnnounceTimer);
    announcedErrorField = null;
    const announcer = byId("formErrorAnnouncer");
    if (announcer) announcer.textContent = "";
    form.inert = false;
    form.replaceChildren();

    for (const field of disease.fields) {
        const group = make("div", undefined, "field");
        const top = make("div", undefined, "field-top");
        const displayLabel = cleanFieldLabel(field);
        const label = make("label", displayLabel);
        const input = make("input");
        input.type = "number";
        input.id = "field_" + field.key;
        input.name = "inputs." + field.key;
        input.value = String(field.default);
        input.min = String(field.min);
        input.max = String(field.max);
        input.step = String(field.step || 1);
        input.inputMode = field.step && field.step < 1 ? "decimal" : "numeric";
        input.setAttribute("aria-invalid", "false");
        input.dataset.error = input.id + "_error";
        label.htmlFor = input.id;

        const missingBtn = make("button", "Chưa biết", "missing-toggle");
        missingBtn.type = "button";
        missingBtn.setAttribute("aria-pressed", "false");
        missingBtn.setAttribute("aria-label", "Đánh dấu " + displayLabel + " là chưa biết");
        top.append(label, missingBtn);

        const range = make("small", numberFormat.format(field.min) + " – " + numberFormat.format(field.max));
        range.id = input.id + "_range";
        input.setAttribute("aria-describedby", range.id);
        const entry = make("div", undefined, "entry");
        entry.append(input, range);

        const fieldError = make("p", undefined, "field-error");
        fieldError.id = input.id + "_error";
        fieldError.hidden = true;

        const sliderWrap = make("div", undefined, "slider-wrap");
        const slider = make("input", undefined, "metric-slider");
        slider.type = "range";
        slider.min = String(field.min);
        slider.max = String(field.max);
        slider.step = String(field.step || 1);
        slider.setAttribute("aria-label", "Thanh trượt " + displayLabel);
        syncSliderVars(slider, Number(field.default));
        slider.setAttribute("aria-valuetext", numberFormat.format(Number(field.default)));
        sliderWrap.append(slider);

        let savedBeforeMissing = String(field.default);

        slider.addEventListener("input", () => {
            const val = Number(slider.value);
            input.value = slider.value;
            input.placeholder = "";
            savedBeforeMissing = slider.value;
            syncSliderVars(slider, val);
            slider.setAttribute("aria-valuetext", numberFormat.format(val));
            group.classList.remove("is-missing");
            missingBtn.setAttribute("aria-pressed", "false");
            clearFieldError(input);
            clearFormErrorList();
            updatePresetHighlight(null);
            markResultStale();
            updateWaitingPlaceholder();
            scheduleLiveDiagnosis();
        });

        input.addEventListener("input", () => {
            clearFormErrorList();
            updatePresetHighlight(null);
            markResultStale();
            if (input.value === "" && !input.validity?.badInput) {
                input.placeholder = "Chưa biết";
                group.classList.add("is-missing");
                missingBtn.setAttribute("aria-pressed", "true");
                slider.disabled = true;
                clearFieldError(input);
            } else {
                const num = Number(input.value);
                input.placeholder = "";
                savedBeforeMissing = input.value;
                group.classList.remove("is-missing");
                missingBtn.setAttribute("aria-pressed", "false");
                slider.disabled = false;
                if (Number.isFinite(num)) {
                    syncSliderVars(slider, num);
                    slider.setAttribute("aria-valuetext", numberFormat.format(num));
                }
                if (input.classList.contains("is-invalid")) {
                    validateSingleField(input, field, disease.dataset, {announce: false});
                }
            }
            updateWaitingPlaceholder();
        });

        input.addEventListener("blur", () => {
            validateSingleField(input, field, disease.dataset, {announce: true});
        });

        missingBtn.addEventListener("click", () => {
            const makeMissing = missingBtn.getAttribute("aria-pressed") !== "true";
            clearFieldError(input);
            clearFormErrorList();
            updatePresetHighlight(null);
            markResultStale();
            if (makeMissing) {
                if (input.value !== "") savedBeforeMissing = input.value;
                input.value = "";
                input.placeholder = "Chưa biết";
                slider.disabled = true;
                group.classList.add("is-missing");
                missingBtn.setAttribute("aria-pressed", "true");
            } else {
                const restored = savedBeforeMissing || String(field.default);
                input.value = restored;
                input.placeholder = "";
                slider.disabled = false;
                group.classList.remove("is-missing");
                missingBtn.setAttribute("aria-pressed", "false");
                syncSliderVars(slider, Number(restored));
                slider.setAttribute("aria-valuetext", numberFormat.format(Number(restored)));
                input.focus();
            }
            updateWaitingPlaceholder();
            scheduleLiveDiagnosis();
        });

        group.append(top, entry, fieldError, sliderWrap);
        form.append(group);
    }

    const errors = make("ul", undefined, "errors");
    errors.id = "diagnosisErrors";
    errors.setAttribute("role", "alert");
    errors.hidden = true;
    const button = make("button", "Chạy suy luận", "submit");
    button.type = "submit";
    form.append(errors, button);
    form.onsubmit = event => runDiagnosis(event, {preserveFocus: false});
}

function clearFormErrorList() {
    const errList = byId("diagnosisErrors");
    if (errList) {
        errList.replaceChildren();
        errList.hidden = true;
    }
}

function clearErrors(form) {
    clearFormErrorList();
    for (const input of form.querySelectorAll?.('input[type="number"]') || []) {
        clearFieldError(input);
    }
}

function showErrors(form, errors) {
    const list = byId("diagnosisErrors");
    const disease = diseases[currentDisease];
    const fieldByKey = Object.fromEntries((disease?.fields || []).map(f => [f.key, f]));
    list.replaceChildren();
    let hasGeneralError = false;

    for (const [path, message] of Object.entries(errors)) {
        const input = form.elements.namedItem(path);
        if (input && path.startsWith("inputs.")) {
            const key = path.slice("inputs.".length);
            const field = fieldByKey[key];
            let inlineMsg = message;
            if (field && disease) {
                if (/trong khoảng|số nguyên/i.test(message)) {
                    inlineMsg = formatFieldGuidance(field, disease.dataset, "range");
                } else if (/số hợp lệ|hữu hạn|phải là số/i.test(message)) {
                    inlineMsg = formatFieldGuidance(field, disease.dataset, "badInput");
                }
            }
            setFieldError(input, inlineMsg, {announce: false});
        } else {
            const li = make("li", message);
            li.id = "error_" + path.replaceAll(".", "_");
            list.append(li);
            hasGeneralError = true;
        }
    }
    list.hidden = !hasGeneralError;
    form.querySelector(".is-invalid")?.focus();
}

async function runDiagnosis(event, {preserveFocus = false} = {}) {
    event.preventDefault();
    const form = event.currentTarget;
    if (form.inert) return;
    const disease = diseases[currentDisease];
    const version = selection;
    clearErrors(form);
    const inputs = {};
    const errors = {};
    for (const field of disease.fields) {
        const el = form.elements.namedItem("inputs." + field.key);
        if (el.validity.badInput) {
            errors[el.name] = formatFieldGuidance(field, disease.dataset, "badInput");
        }
        inputs[field.key] = el.value === "" ? null : el.value;
    }
    if (Object.keys(errors).length) {
        clearResult();
        showErrors(form, errors);
        return;
    }

    const requestId = ++diagnosisRequest;
    const revision = inputRevision;
    const isCurrentRequest = () => version === selection && requestId === diagnosisRequest;
    if (!preserveFocus) form.inert = true;
    const submit = form.querySelector("button[type=submit]");
    submit.disabled = true;
    byId("emptyState").hidden = true;
    byId("resultSection").classList?.add("is-stale");
    if (!preserveFocus) byId("loading").hidden = false;

    try {
        const data = await fetchJson("/api/diagnose", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({disease: currentDisease, inputs}),
        });
        loadHistory();
        if (!isCurrentRequest() || revision !== inputRevision) return;
        renderTrace(data.trace, disease, {preserveWhy: preserveFocus});
        byId("resultSection").hidden = false;
        byId("resultSection").classList?.remove("is-stale");
        const stale = byId("staleNotice");
        if (stale) stale.hidden = true;
        setSubmitStale(false);
        if (!preserveFocus) {
            byId("outputTitle").focus({preventScroll: true});
            if (typeof window !== "undefined" && window.matchMedia?.("(max-width: 980px)").matches) {
                byId("outputTitle").scrollIntoView({block: "start"});
            }
        }
    } catch (error) {
        if (!isCurrentRequest() || revision !== inputRevision) return;
        form.inert = false;
        clearResult();
        showErrors(form, error.fields || {body: "Chưa nhận được kết quả. Vui lòng thử lại."});
    } finally {
        if (isCurrentRequest()) {
            form.inert = false;
            submit.disabled = false;
            byId("loading").hidden = true;
            if (byId("resultSection").hidden) byId("emptyState").hidden = false;
        }
    }
}

/* ===== Comparison, Pipeline & Fuzzy Curve ===== */
function buildSupportGauge(combined, mlScore, ruleScore, hasTargetRules) {
    const svg = makeSvg("svg", {viewBox: "0 0 180 114", class: "gauge-svg", "aria-hidden": "true"});
    if (!svg) return null;
    const cx = 90, cy = 94, r = 68;
    const clamp = v => Math.min(1, Math.max(0, v));
    const pt = frac => {
        const ang = Math.PI * (1 - clamp(frac));
        return [cx + r * Math.cos(ang), cy - r * Math.sin(ang)];
    };
    const arcLen = Math.PI * r;
    const clampedCombined = clamp(combined);

    const bgPath = makeSvg("path", {
        d: `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`,
        fill: "none", stroke: "var(--surface-3)", "stroke-width": 13, "stroke-linecap": "round",
    });
    const fgPath = makeSvg("path", {
        d: `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`,
        fill: "none", stroke: "var(--tone-accent)", "stroke-width": 13, "stroke-linecap": "round",
        class: "gauge-arc-fg",
    });
    fgPath.style?.setProperty?.("--arc-total", arcLen.toFixed(1));
    fgPath.style?.setProperty?.("--arc-offset", (arcLen * (1 - clampedCombined)).toFixed(1));

    // 50% threshold tick at top center
    const tick = makeSvg("line", {
        x1: cx, y1: cy - r - 11, x2: cx, y2: cy - r + 11,
        stroke: "var(--ink)", "stroke-width": 2, "stroke-dasharray": "3 2", opacity: 0.72,
    });
    const tickLabel = makeSvg("text", {
        x: cx, y: 11, "text-anchor": "middle", fill: "var(--muted)", "font-size": 10, "font-family": "var(--font-mono)",
    });
    tickLabel.textContent = "50%";
    const leftLabel = makeSvg("text", {x: 16, y: 110, fill: "var(--muted)", "font-size": 9.5, "font-family": "var(--font-mono)"});
    leftLabel.textContent = "0%";
    const rightLabel = makeSvg("text", {x: 164, y: 110, "text-anchor": "end", fill: "var(--muted)", "font-size": 9.5, "font-family": "var(--font-mono)"});
    rightLabel.textContent = "100%";

    // Animated pointer needle sweeping to combined_score
    const needleGroup = makeSvg("g", {class: "gauge-needle"});
    const deg = -90 + clampedCombined * 180;
    needleGroup.style?.setProperty?.("--needle-deg", deg.toFixed(1) + "deg");
    needleGroup.append(
        makeSvg("line", {x1: cx, y1: cy, x2: cx, y2: cy - r + 14, stroke: "var(--tone-accent)", "stroke-width": 2.4, "stroke-linecap": "round"}),
        makeSvg("circle", {cx, cy, r: 4.5, fill: "var(--tone-accent)", stroke: "var(--surface)", "stroke-width": 2})
    );

    svg.append(bgPath, fgPath, tick, tickLabel, leftLabel, rightLabel, needleGroup);

    // Marker pins for ML and Rule with spring pop-in
    const [mx, my] = pt(mlScore);
    const mlPin = makeSvg("circle", {cx: mx.toFixed(1), cy: my.toFixed(1), r: 4.8, fill: "var(--brand)", stroke: "var(--surface)", "stroke-width": 2, class: "gauge-pin"});
    mlPin.style?.setProperty?.("--delay", "240ms");
    const mlTitle = makeSvg("title");
    mlTitle.textContent = "ML: " + scoreFormat.format(mlScore);
    mlPin.append(mlTitle);
    svg.append(mlPin);

    if (ruleScore !== null) {
        const [rx, ry] = pt(ruleScore);
        const ripple = makeSvg("circle", {cx: rx.toFixed(1), cy: ry.toFixed(1), r: 5, fill: "none", stroke: "var(--conflict-accent)", "stroke-width": 1.6, class: "gauge-pin-pulse"});
        const rulePin = makeSvg("circle", {cx: rx.toFixed(1), cy: ry.toFixed(1), r: 4.8, fill: "var(--conflict-accent)", stroke: "var(--surface)", "stroke-width": 2, class: "gauge-pin"});
        rulePin.style?.setProperty?.("--delay", "360ms");
        const ruleTitle = makeSvg("title");
        ruleTitle.textContent = "Hệ luật: " + scoreFormat.format(ruleScore);
        rulePin.append(ruleTitle);
        svg.append(ripple, rulePin);
    }

    const wrap = make("div", undefined, "gauge-wrap");
    wrap.setAttribute?.("aria-hidden", "true");
    const legend = make("div", undefined, "gauge-legend");
    const mlKey = make("span", undefined, "gauge-key");
    mlKey.append(make("i"), "ML");
    legend.append(mlKey);
    if (ruleScore !== null) {
        const ruleKey = make("span", undefined, "gauge-key is-rule");
        ruleKey.append(make("i"), "Luật");
        legend.append(ruleKey);
    }
    wrap.append(svg, make("span", hasTargetRules ? "Kim: điểm kết hợp" : "Kim: điểm ML", "gauge-caption"), legend);
    return wrap;
}

function buildCompareStrip(mlScore, ruleScore, combinedScore, hasTargetRules) {
    const strip = make("div", undefined, "compare-strip");
    strip.append(make("strong", "So sánh điểm hỗ trợ", "compare-title"));
    const items = [{label: "ML", val: mlScore, cls: "", delay: "40ms"}];
    if (hasTargetRules || ruleScore !== null) {
        items.push(
            {label: "Hệ luật", val: ruleScore, cls: " is-rule", delay: "130ms"},
            {label: "Kết hợp", val: combinedScore, cls: " is-combined", delay: "220ms"}
        );
    }
    for (const item of items) {
        const row = make("div", undefined, "compare-row");
        const track = make("div", undefined, "compare-track");
        const fill = make("div", undefined, "compare-fill" + item.cls + (item.val === null ? " is-empty" : ""));
        if (item.val !== null && fill.style) {
            fill.style.width = (Math.min(1, Math.max(0, item.val)) * 100).toFixed(1) + "%";
            fill.style.setProperty?.("--delay", item.delay);
        }
        track.append(fill);
        row.append(
            make("span", item.label),
            track,
            make("span", item.val === null ? "—" : scoreFormat.format(item.val))
        );
        strip.append(row);
    }
    const axis = make("div", undefined, "compare-axis");
    axis.append(make("span", "0%"), make("span", "Ngưỡng 50%"), make("span", "100%"));
    strip.append(axis);
    if (ruleScore === null) {
        strip.append(make("p", hasTargetRules ? "Không có luật đích khớp." : "Bộ dữ liệu chưa có luật đích.", "compare-note"));
    }
    return strip;
}

function makePipeConnector(symbol, delayMs) {
    const svg = makeSvg("svg", {viewBox: "0 0 36 18", class: "pipe-connector", "aria-hidden": "true"});
    if (!svg) return make("span", symbol, "pipe-op");
    if (symbol === "+") {
        svg.append(
            makeSvg("line", {x1: 2, y1: 9, x2: 34, y2: 9, class: "pipe-conn-base"}),
            makeSvg("circle", {cx: 18, cy: 9, r: 7.5, fill: "var(--surface)", stroke: "var(--line-strong)", "stroke-width": 1.4}),
            makeSvg("path", {d: "M15 9h6M18 6v6", stroke: "var(--brand)", "stroke-width": 1.8, "stroke-linecap": "round"})
        );
    } else {
        const pulse = makeSvg("path", {d: "M 2 9 L 30 9", class: "pipe-conn-pulse"});
        pulse.style?.setProperty?.("--delay", delayMs + "ms");
        svg.append(
            makeSvg("path", {d: "M 2 9 L 30 9 M 25 4 L 31 9 L 25 14", class: "pipe-conn-base"}),
            pulse
        );
    }
    return svg;
}

function buildFuzzyCurveFigure(fact, disease, dataset, index) {
    if (typeof document.createElementNS !== "function") return null;
    const spec = findFactSpec(dataset, fact.key, disease);
    const field = disease.fields.find(f => f.key === fact.feature);
    if (!spec || !field) return null;

    const min = field.min;
    const max = field.max;
    const span = max - min || 1;
    const w = 108, h = 42, padX = 6, padY = 6;
    const xOf = v => padX + (Math.min(max, Math.max(min, v)) - min) / span * (w - padX * 2);
    const yOf = m => h - padY - Math.min(1, Math.max(0, m)) * (h - padY * 2);

    let pts = [];
    if (spec.kind === "ramp") {
        const [lo, hi] = spec.bounds;
        pts = [[xOf(min), yOf(0)], [xOf(lo), yOf(0)], [xOf(hi), yOf(1)], [xOf(max), yOf(1)]];
    } else if (spec.kind === "at_least") {
        const cut = spec.bounds;
        pts = [[xOf(min), yOf(0)], [xOf(cut), yOf(0)], [xOf(cut), yOf(1)], [xOf(max), yOf(1)]];
    } else if (spec.kind === "between") {
        const [lo, hi] = spec.bounds;
        pts = [[xOf(min), yOf(0)], [xOf(lo), yOf(0)], [xOf(lo), yOf(1)], [xOf(hi), yOf(1)], [xOf(hi), yOf(0)], [xOf(max), yOf(0)]];
    }
    if (!pts.length) return null;

    const lineStr = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const areaStr = `${xOf(min).toFixed(1)},${yOf(0).toFixed(1)} ${lineStr} ${xOf(max).toFixed(1)},${yOf(0).toFixed(1)}`;

    const svg = makeSvg("svg", {viewBox: `0 0 ${w} ${h}`, class: "fuzzy-curve-svg", "aria-hidden": "true"});
    const cutY = yOf(0.5).toFixed(1);
    const curveLine = makeSvg("polyline", {points: lineStr, class: "fuzzy-curve-line"});
    curveLine.style?.setProperty?.("--delay", (60 + index * 70) + "ms");

    svg.append(
        makeSvg("polygon", {points: areaStr, class: "fuzzy-curve-area"}),
        makeSvg("line", {x1: padX, y1: cutY, x2: w - padX, y2: cutY, class: "fuzzy-curve-cut"}),
        curveLine
    );

    if (fact.value !== null && fact.membership !== null) {
        const vx = xOf(fact.value);
        const vy = yOf(fact.membership);
        const isPartial = fact.membership > 0 && fact.membership < 1;
        const dotColor = fact.membership >= 1 ? "var(--brand)" : (isPartial ? "var(--mod-accent)" : "var(--muted)");
        const drop = makeSvg("line", {x1: vx.toFixed(1), y1: vy.toFixed(1), x2: vx.toFixed(1), y2: yOf(0).toFixed(1), class: "fuzzy-curve-drop"});
        drop.style?.setProperty?.("--tone-dot", dotColor);
        const dot = makeSvg("circle", {cx: vx.toFixed(1), cy: vy.toFixed(1), r: 3.8, fill: dotColor, stroke: "var(--surface)", "stroke-width": 1.6, class: "fuzzy-curve-dot"});
        dot.style?.setProperty?.("--dot-delay", (260 + index * 70) + "ms");
        svg.append(drop, dot);
    }

    const fig = make("figure", undefined, "fuzzy-curve-figure");
    fig.append(svg);
    return fig;
}

function renderLivePipeline(trace, disease, missing) {
    const container = byId("livePipeline");
    const details = byId("fusionDetails");
    if (!container || !details) return;
    const result = trace.result;
    const targetRules = trace.fired_rules.filter(r => r.used_in_fusion);

    const head = make("div", undefined, "pipeline-head");
    head.append(make("p", "Công thức phép gộp", "pipeline-title"));

    // Copy formula button (follows copy-button guide)
    const copyWrap = make("span", undefined, "copy-wrap");
    const copyBtn = make("button", undefined, "copy-btn");
    copyBtn.type = "button";
    copyBtn.setAttribute?.("command", "--copy");
    copyBtn.setAttribute?.("commandfor", "fusionFormulaText");
    copyBtn.setAttribute?.("aria-label", "Sao chép công thức phép gộp");
    copyBtn.append(
        make("span", "⧉", "icon-copy"),
        make("span", "✓", "icon-check"),
        make("span", "Chép công thức")
    );
    const copyTip = make("span", "", "copy-tip");
    copyTip.setAttribute?.("role", "status");
    copyWrap.append(copyBtn, copyTip);
    head.append(copyWrap);

    const nodes = make("div", undefined, "pipeline-nodes");
    const mlNode = make("div", undefined, "pipe-node");
    mlNode.style?.setProperty?.("--delay", "20ms");
    mlNode.append(
        make("small", "Nhánh ML · " + trace.ml.model + (missing.length ? " (điền trung vị)" : "")),
        make("strong", scoreFormat.format(trace.ml.score))
    );

    const ruleNode = make("div", undefined, "pipe-node" + (result.rule_score === null ? " is-inactive" : ""));
    ruleNode.style?.setProperty?.("--delay", "110ms");
    ruleNode.append(
        make("small", result.rule_score === null
            ? (disease.has_target_rules ? "Luật đích (0 khớp)" : "Chưa có luật đích")
            : ("Luật đích (" + targetRules.length + " luật khớp)")),
        make("strong", result.rule_score === null ? "Chưa có điểm" : scoreFormat.format(result.rule_score))
    );

    const finalNode = make("div", undefined, "pipe-node is-final");
    finalNode.style?.setProperty?.("--delay", "200ms");
    finalNode.append(
        make("small", (disease.has_target_rules ? "Kết hợp" : "Điểm ML") + " · Nhãn " + result.predicted_label),
        make("strong", scoreFormat.format(result.combined_score))
    );

    nodes.append(mlNode, makePipeConnector("+", 90), ruleNode, makePipeConnector("→", 180), finalNode);

    const formula = make("div", undefined, "formula-box");
    formula.id = "fusionFormulaText";
    if (result.rule_score === null) {
        formula.append(
            make("span", "Không có luật đích kích hoạt — giữ nguyên điểm ML:"),
            "C_new = p = " + mathFormat.format(trace.ml.score) + " (" + scoreFormat.format(result.combined_score) + ")"
        );
    } else {
        if (targetRules.length > 1) {
            const factors = targetRules.map(r => "(1 − " + mathFormat.format(r.cf) + ")").join(" × ");
            formula.append(make("span", "1) Gộp " + targetRules.length + " luật đích: C_rule = 1 − " + factors + " = " + mathFormat.format(result.rule_score)));
        }
        formula.append(
            make("span", (targetRules.length > 1 ? "2) " : "") + "Gộp ML một lần: C_new = C_rule + p × (1 − C_rule)"),
            mathFormat.format(result.rule_score) + " + " + mathFormat.format(trace.ml.score) + " × (1 − " + mathFormat.format(result.rule_score) + ") = " + mathFormat.format(result.combined_score)
        );
    }

    container.replaceChildren(make("p", disease.has_target_rules ? "Sơ đồ kết hợp điểm" : "Sơ đồ điểm ML", "pipeline-title"), nodes);
    container.hidden = false;
    details.replaceChildren(head, formula);
    details.hidden = false;
}

/* ===== Main Trace Renderer ===== */
function renderTrace(trace, disease, {preserveWhy = false} = {}) {
    const result = trace.result;
    const inputs = byId("traceInputs");
    const facts = byId("traceFacts");
    const rules = byId("traceRules");
    const summary = byId("traceResult");
    inputs.replaceChildren();
    facts.replaceChildren();
    rules.replaceChildren();

    const missing = [];
    disease.fields.forEach((field, idx) => {
        const matched = trace.facts.find(fact => fact.feature === field.key);
        const value = matched?.value;
        const unit = matched?.unit;
        if (value == null) missing.push(field.key);
        const item = make("li", undefined, "trace-input-chip" + (value == null ? " is-missing" : ""));
        item.style?.setProperty?.("--delay", (idx * 45) + "ms");
        const labelText = cleanFieldLabel(field);
        const showUnit = unit && unit !== "years" && !labelText.includes(unit);
        item.append(
            make("span", labelText + " · "),
            make("strong", value == null ? "Chưa biết" : (numberFormat.format(value) + (showUnit ? " " + unit : "")))
        );
        inputs.append(item);
    });

    const derivedFacts = trace.facts.filter(f => f.key !== null);
    derivedFacts.forEach((fact, idx) => {
        const row = make("li", undefined, "fact-card");
        row.style?.setProperty?.("--delay", (idx * 65) + "ms");
        const head = make("div", undefined, "fact-head");
        const isPartial = fact.membership !== null && fact.membership > 0 && fact.membership < 1;
        const stateText = fact.value_boolean === null
            ? "Chưa biết"
            : (isPartial ? "Mờ " + scoreFormat.format(fact.membership) : (fact.value_boolean ? "Đúng" : "Sai"));
        const stateCls = fact.value_boolean === null ? "is-unknown" : (fact.value_boolean ? "is-true" : "is-false");
        head.append(
            make("b", factLabels[fact.key] || fact.key),
            make("span", stateText, "fact-status " + stateCls)
        );
        row.append(head);

        const curveFig = buildFuzzyCurveFigure(fact, disease, trace.target, idx);
        if (fact.membership !== null || curveFig) {
            const bodyGrid = make("div", undefined, "fact-body-grid" + (curveFig ? "" : " is-bar-only"));
            if (fact.membership !== null) {
                const meterRow = make("div", undefined, "fact-meter-row");
                const meter = make("div", undefined, "fact-meter");
                const fill = make("div", undefined, "fact-meter-fill" + (fact.membership >= 1 ? " is-true" : (isPartial ? " is-boundary" : "")));
                if (fill.style) {
                    fill.style.width = (Math.min(1, Math.max(0, fact.membership)) * 100).toFixed(1) + "%";
                    fill.style.setProperty?.("--delay", (80 + idx * 70) + "ms");
                }
                meter.append(fill);
                const labelVal = "μ = " + scoreFormat.format(fact.membership) + (isPartial ? " (mờ liên tục)" : "");
                meterRow.append(meter, make("span", labelVal, "fact-meter-val"));
                bodyGrid.append(meterRow);
            } else {
                bodyGrid.append(make("span", "Chưa có giá trị để tính mức liên thuộc", "fact-meter-val"));
            }
            if (curveFig) bodyGrid.append(curveFig);
            row.append(bodyGrid);
        }
        facts.append(row);
    });
    if (!facts.children.length) {
        facts.append(make("li", "Bộ dữ liệu này chưa có dữ kiện dẫn xuất cho hệ luật.", "trace-empty"));
    }

    trace.fired_rules.forEach((rule, idx) => {
        const row = make("li", undefined, "rule-card" + (rule.used_in_fusion ? "" : " is-secondary"));
        row.style?.setProperty?.("--delay", (idx * 75) + "ms");
        const top = make("div", undefined, "rule-top");
        const left = make("div", undefined, "rule-top-left");
        left.append(
            make("code", rule.id),
            make("span", rule.used_in_fusion ? "Dùng để gộp" : "Luật phụ", "rule-role")
        );
        const cfLabel = (rule.base_cf != null && rule.degree != null && rule.degree < 1)
            ? ("CF " + scoreFormat.format(rule.cf) + " (" + scoreFormat.format(rule.base_cf) + " × μ " + scoreFormat.format(rule.degree) + ")")
            : ("CF " + scoreFormat.format(rule.cf));
        top.append(left, make("span", cfLabel, "rule-cf"));

        const conds = make("div", undefined, "rule-conds");
        conds.append(make("span", "NẾU:"));
        rule.conditions.forEach((cond, cIdx) => {
            if (cIdx > 0) conds.append(make("span", "và"));
            conds.append(make("span", factLabels[cond] || cond, "cond-pill"));
        });

        const cfBar = make("div", undefined, "rule-cf-bar");
        const cfFill = make("div", undefined, "rule-cf-fill");
        if (cfFill.style) {
            cfFill.style.width = (Math.min(1, Math.max(0, rule.cf)) * 100).toFixed(1) + "%";
            cfFill.style.setProperty?.("--delay", (120 + idx * 75) + "ms");
        }
        cfBar.append(cfFill);

        row.append(top, make("p", rule.conclusion, "rule-conclusion"), conds, cfBar);
        rules.append(row);
    });
    if (!rules.children.length) {
        rules.append(make("li", disease.has_target_rules ? "Chưa có luật nào khớp." : "Bộ dữ liệu này chưa có luật đích.", "trace-empty"));
    }

    // Semantic tone & streamlined presentation-first result
    const mlScore = trace.ml.score;
    const ruleScore = result.rule_score;
    const combined = result.combined_score;
    const mlPos = mlScore >= 0.5;
    const finalPos = result.predicted_label === 1;
    const scoreIncreased = ruleScore !== null && combined > mlScore + 1e-4;
    const allMissing = disease.fields.length > 0 && missing.length === disease.fields.length;
    const isOpen = preserveWhy ? whyExpanded : false;
    whyExpanded = isOpen;

    const tone = !finalPos
        ? "negative"
        : (combined >= 0.7 ? "high" : "moderate");
    summary.setAttribute?.("data-tone", tone);

    let verdictText;
    const thresholdWord = combined === 0.5 ? "đạt" : "vượt";
    if (allMissing) {
        verdictText = "Chưa nhập chỉ số bệnh nhân — điểm hiện tại chỉ phản ánh trung vị tập train (" +
            (finalPos ? thresholdWord + " ngưỡng 50%" : "dưới ngưỡng 50%") + ").";
    } else if (ruleScore !== null) {
        if (!mlPos && finalPos) {
            verdictText = "Điểm " + thresholdWord + " ngưỡng 50% sau khi kết hợp luật.";
        } else if (finalPos) {
            verdictText = scoreIncreased
                ? "Điểm " + thresholdWord + " ngưỡng 50% và tăng thêm khi kết hợp luật."
                : "Điểm " + thresholdWord + " ngưỡng 50% sau khi kết hợp luật.";
        } else {
            verdictText = "Điểm vẫn dưới ngưỡng 50% sau khi kết hợp luật.";
        }
    } else {
        verdictText = finalPos
            ? "Điểm " + thresholdWord + " ngưỡng 50% theo mô hình ML."
            : "Điểm dưới ngưỡng 50% theo mô hình ML.";
    }
    const verdictEl = make("p", verdictText, "result-verdict");

    const scoreLine = make("div", undefined, "result-score-line");
    const termWrap = make("span", undefined, "score-term");
    termWrap.append(make("span", "Điểm hỗ trợ"));
    const infoBtn = make("button", undefined, "info-btn");
    infoBtn.type = "button";
    infoBtn.setAttribute?.("popovertarget", "supportScoreInfo");
    infoBtn.setAttribute?.("aria-label", "Giải thích Điểm hỗ trợ");
    const infoGlyph = make("span", "ⓘ");
    infoGlyph.setAttribute?.("aria-hidden", "true");
    infoBtn.append(infoGlyph);
    termWrap.append(infoBtn);

    const transition = make("div", undefined, "score-transition");
    const mlPart = make("span", undefined, "score-part is-ml");
    const mlNumEl = make("strong", scoreFormat.format(mlScore), "score-ml-num");
    mlPart.append(mlNumEl, make("span", "(ML)", "score-tag"));

    if (disease.has_target_rules || ruleScore !== null) {
        const arrow = make("span", "→", "score-arrow");
        arrow.setAttribute?.("aria-hidden", "true");
        const finalPart = make("span", undefined, "score-part is-final");
        const finalNumEl = make("strong", scoreFormat.format(combined), "score-final-num");
        finalPart.append(finalNumEl, make("span", "(ML + luật)", "score-tag"));
        transition.append(mlPart, arrow, finalPart);
    } else {
        mlNumEl.className = "score-final-num";
        transition.append(mlPart);
    }
    scoreLine.append(termWrap, transition);

    const visuals = make("div", undefined, "result-visuals");
    const gauge = buildSupportGauge(combined, mlScore, ruleScore, disease.has_target_rules);
    if (gauge) visuals.append(gauge);
    visuals.append(buildCompareStrip(mlScore, ruleScore, combined, disease.has_target_rules));

    const targetRules = trace.fired_rules.filter(r => r.used_in_fusion);
    const secondaryRules = trace.fired_rules.filter(r => !r.used_in_fusion);

    let whyLabel = "Vì sao có kết quả này?";
    if (scoreIncreased) {
        whyLabel = "Vì sao điểm tăng?";
    } else if (disease.has_target_rules && ruleScore === null) {
        whyLabel = "Vì sao điểm không đổi?";
    }

    const whyRow = make("div", undefined, "why-row");
    const whyBtn = make("button", undefined, "why-toggle");
    whyBtn.type = "button";
    whyBtn.setAttribute?.("aria-expanded", String(isOpen));
    whyBtn.setAttribute?.("aria-controls", "whyExplainPanel");
    whyBtn.append(make("span", whyLabel));
    const whyChevron = make("span", "▾", "why-chevron");
    whyChevron.setAttribute?.("aria-hidden", "true");
    whyBtn.append(whyChevron);
    whyRow.append(whyBtn);

    let whySentence;
    if (ruleScore !== null) {
        if (!mlPos && finalPos) {
            whySentence = "Mô hình ML cho điểm dưới ngưỡng (" + scoreFormat.format(mlScore) +
                "), nhưng " + targetRules.length + " luật đích khớp đạt " + scoreFormat.format(ruleScore) +
                ", kéo điểm kết hợp lên " + scoreFormat.format(combined) + ".";
        } else if (targetRules.length > 1) {
            whySentence = "Mô hình ML cho " + scoreFormat.format(mlScore) + " và có " + targetRules.length +
                " luật đích cùng khớp (tổng điểm luật " + scoreFormat.format(ruleScore) +
                "), gộp với ML một lần cho ra " + scoreFormat.format(combined) + ".";
        } else {
            whySentence = "Mô hình ML cho " + scoreFormat.format(mlScore) + " và có 1 luật đích khớp (" +
                scoreFormat.format(ruleScore) + "); điểm kết hợp là " + scoreFormat.format(combined) + ".";
        }
        if (secondaryRules.length) {
            whySentence += " Ngoài ra có " + secondaryRules.length + " luật phụ hiển thị trong Chi tiết kỹ thuật, không cộng vào điểm.";
        }
    } else if (disease.has_target_rules) {
        whySentence = "Không có luật đích nào khớp với các chỉ số hiện tại, nên điểm kết hợp giữ nguyên theo ML.";
    } else {
        whySentence = "Bộ dữ liệu này chưa có luật đích nên điểm kết hợp giữ nguyên theo mô hình ML.";
    }

    const whyPanel = make("div", undefined, "why-explain");
    whyPanel.id = "whyExplainPanel";
    whyPanel.hidden = !isOpen;
    whyPanel.append(make("p", whySentence, "why-text"));
    if (missing.length) {
        const missingLabels = disease.fields.filter(field => missing.includes(field.key)).map(cleanFieldLabel);
        whyPanel.append(make("p", "Đã nhập " + (disease.fields.length - missing.length) + "/" + disease.fields.length +
            " chỉ số. ML dùng trung vị học từ train cho " + missingLabels.join(", ") + "; hệ luật giữ dữ kiện thiếu ở trạng thái chưa biết.", "why-note"));
    }

    whyBtn.addEventListener?.("click", () => {
        whyExpanded = !whyExpanded;
        whyBtn.setAttribute("aria-expanded", String(whyExpanded));
        whyPanel.hidden = !whyExpanded;
    });

    summary.replaceChildren(verdictEl, scoreLine, visuals, whyRow, whyPanel);

    renderLivePipeline(trace, disease, missing);
}

/* ===== CV Benchmark Chart with Linked Brushing, Sortable Table & Filtered Tree Cards ===== */
function setLinkedModelHighlight(modelName) {
    for (const row of byId("modelChart")?.querySelectorAll?.(".bar-row") || []) {
        row.classList.toggle("is-linked", Boolean(modelName) && row.dataset.model === modelName);
    }
    for (const tr of byId("modelTable")?.tBodies?.[0]?.rows || []) {
        tr.classList.toggle("is-linked", Boolean(modelName) && tr.dataset.model === modelName);
    }
}

function renderModelChart(data, metricKey) {
    const card = byId("modelChart");
    if (!card || !data?.stats?.length) return;
    card.replaceChildren();

    const baseline = data.stats.find(m => m.name.toLowerCase().includes("baseline"));
    const baselineVal = baseline ? baseline[metricKey] : null;

    const legend = make("div", undefined, "chart-legend");
    legend.append(make("strong", "So sánh " + (METRIC_LABELS[metricKey] || metricKey)));
    const items = make("div", undefined, "legend-items");
    items.append(
        make("span", "Mô hình chọn", "legend-dot"),
        make("span", "Mô hình khác", "legend-dot is-other")
    );
    if (baselineVal != null) {
        items.append(make("span", "Mốc Baseline (" + numberFormat.format(baselineVal) + "%)", "legend-dot is-baseline"));
    }
    legend.append(items);

    const chart = make("div", undefined, "bar-chart");
    data.stats.forEach((model, idx) => {
        const val = model[metricKey];
        const isChosen = model.name === data.selected_model_name;
        const isBase = model === baseline;
        const row = make("div", undefined, "bar-row" + (isChosen ? " is-chosen" : "") + (isBase ? " is-baseline" : ""));
        row.dataset.model = model.name;
        row.addEventListener("pointerenter", () => setLinkedModelHighlight(model.name));
        row.addEventListener("pointerleave", () => setLinkedModelHighlight(null));

        const nameEl = make("span", model.name, "bar-name");
        const lane = make("div", undefined, "bar-lane");
        if (val != null) {
            const fill = make("div", undefined, "bar-fill");
            fill.style.width = Math.min(100, Math.max(0, val)) + "%";
            fill.style.setProperty("--delay", (idx * 48) + "ms");
            lane.append(fill);
            if (metricKey === "f1" && model.cv_std != null && model.cv_std > 0) {
                const lo = Math.max(0, val - model.cv_std);
                const hi = Math.min(100, val + model.cv_std);
                const whisker = make("div", undefined, "bar-whisker");
                whisker.style.left = lo + "%";
                whisker.style.width = Math.max(0.5, hi - lo) + "%";
                whisker.style.setProperty("--whisker-delay", (260 + idx * 48) + "ms");
                lane.append(whisker);
            }
        }
        if (baselineVal != null) {
            const ref = make("div", undefined, "bar-ref-line");
            ref.style.left = Math.min(100, Math.max(0, baselineVal)) + "%";
            lane.append(ref);
        }
        const valText = val == null
            ? "—"
            : (metricKey === "f1" && model.cv_std != null
                ? numberFormat.format(val) + " ± " + numberFormat.format(model.cv_std)
                : numberFormat.format(val) + "%");
        row.append(nameEl, lane, make("span", valText, "bar-val"));
        chart.append(row);
    });

    card.append(legend, chart);
    card.hidden = false;
}

function initChartMetricSwitcher() {
    const switcher = byId("chartMetricSwitcher");
    if (!switcher) return;
    switcher.addEventListener("click", event => {
        const btn = event.target.closest?.("button[data-metric]");
        if (!btn) return;
        currentChartMetric = btn.dataset.metric;
        for (const item of switcher.querySelectorAll("button")) {
            item.setAttribute("aria-pressed", String(item === btn));
        }
        if (currentModelData) renderModelChart(currentModelData, currentChartMetric);
    });
}

function renderTreeCards(rawRules, filter = currentTreeFilter) {
    const container = byId("treeCards");
    if (!container) return;
    container.replaceChildren();
    if (!rawRules) return;
    const lines = rawRules.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
    const parsed = lines.map(line => {
        const m = line.match(/^IF\s+(.+?)\s+THEN\s+Class=(\d+)\s+\(n=(\d+)\)$/);
        return m ? {conds: m[1].split(/\s+AND\s+/), cls: m[2], count: m[3], raw: line} : {raw: line, cls: null};
    });

    const total = parsed.length;
    const posCount = parsed.filter(p => p.cls === "1").length;
    const negCount = parsed.filter(p => p.cls === "0").length;
    for (const btn of byId("treeFilterGroup")?.querySelectorAll?.("button") || []) {
        const f = btn.dataset.treeFilter;
        if (f === "all") btn.textContent = "Tất cả (" + total + ")";
        else if (f === "1") btn.textContent = "Lớp 1 · Dương (" + posCount + ")";
        else if (f === "0") btn.textContent = "Lớp 0 · Âm (" + negCount + ")";
    }

    const visible = filter === "all" ? parsed : parsed.filter(p => p.cls === filter);
    visible.forEach((item, idx) => {
        const card = make("div", undefined, "tree-path");
        card.style?.setProperty?.("--delay", (Math.min(idx, 12) * 32) + "ms");
        if (!item.conds) {
            card.append(make("span", item.raw, "tree-cond"));
            container.append(card);
            return;
        }
        const condWrap = make("div", undefined, "tree-conds");
        for (const part of item.conds) {
            condWrap.append(make("span", part, "tree-cond"));
        }
        const leaf = make("div", undefined, "tree-leaf");
        const isPos = item.cls === "1";
        leaf.append(
            make("span", isPos ? "Lớp 1 · Dương" : "Lớp 0 · Âm", "leaf-pill " + (isPos ? "is-pos" : "is-neg")),
            make("span", "n = " + item.count, "leaf-count")
        );
        card.append(condWrap, leaf);
        container.append(card);
    });
}

function initTreeControls() {
    const toggle = byId("treeRawToggle");
    toggle?.addEventListener("click", () => {
        const showRaw = toggle.getAttribute("aria-pressed") !== "true";
        toggle.setAttribute("aria-pressed", String(showRaw));
        toggle.textContent = showRaw ? "Thẻ phân nhánh" : "Văn bản thô";
        byId("treeRules").hidden = !showRaw;
        byId("treeCards").hidden = showRaw;
    });

    const filterGroup = byId("treeFilterGroup");
    filterGroup?.addEventListener("click", event => {
        const btn = event.target.closest?.("button[data-tree-filter]");
        if (!btn) return;
        currentTreeFilter = btn.dataset.treeFilter;
        for (const item of filterGroup.querySelectorAll("button")) {
            item.setAttribute("aria-pressed", String(item === btn));
        }
        if (currentModelData?.tree_rules) renderTreeCards(currentModelData.tree_rules, currentTreeFilter);
    });
}

function applyV2ExperimentFilter(filter = "all") {
    const target = filter || "all";
    const group = byId("v2ExpFilterGroup");
    for (const btn of group?.querySelectorAll?.("button[data-exp-filter]") || []) {
        btn.setAttribute("aria-pressed", String(btn.dataset.expFilter === target));
    }
    const host = byId("v2Experiments");
    for (const card of host?.querySelectorAll?.(".v2-fig-card[data-exp-group]") || []) {
        card.hidden = target !== "all" && card.dataset.expGroup !== target;
    }
}

function initV2ExperimentControls() {
    const group = byId("v2ExpFilterGroup");
    if (!group) return;
    group.addEventListener("click", event => {
        const btn = event.target.closest?.("button[data-exp-filter]");
        if (!btn) return;
        applyV2ExperimentFilter(btn.dataset.expFilter || "all");
    });
}

/* ===== Sortable Table (follows sortable-table & dynamic-sort guides) ===== */
function reorderRows(container, orderedNodes) {
    const move = typeof Element !== "undefined" && Object.hasOwn(Element.prototype, "moveBefore")
        ? node => container.moveBefore(node, null)
        : node => container.append(node);
    for (const node of orderedNodes) move(node);
}

function sortModelTableBy(table, th, direction, {animate = true} = {}) {
    const tbody = table.tBodies[0];
    const index = th.cellIndex;
    const type = th.dataset.type || "text";
    const factor = direction === "ascending" ? 1 : -1;
    const rows = [...tbody.rows];

    rows.sort((a, b) => {
        const cellA = a.cells[index];
        const cellB = b.cells[index];
        if (type === "number") {
            const rawA = cellA.dataset.value;
            const rawB = cellB.dataset.value;
            const numA = rawA === "" || rawA === undefined ? null : Number(rawA);
            const numB = rawB === "" || rawB === undefined ? null : Number(rawB);
            if (numA === null && numB === null) return 0;
            if (numA === null) return 1;
            if (numB === null) return -1;
            return factor * (numA - numB);
        }
        const txtA = cellA.dataset.value ?? cellA.textContent.trim();
        const txtB = cellB.dataset.value ?? cellB.textContent.trim();
        return factor * collator.compare(txtA, txtB);
    });

    const update = () => reorderRows(tbody, rows);
    if (!animate || table.hidden) {
        update();
    } else if (typeof table.startViewTransition === "function") {
        runViewTransition(table, update);
    } else {
        runViewTransition(document, update);
    }
}

function handleTableSortTrigger(table, button) {
    const th = button.closest("th");
    if (!th) return;
    const current = th.getAttribute("aria-sort");
    const direction = current === "ascending" ? "descending" : "ascending";
    for (const header of table.tHead.rows[0].cells) header.removeAttribute("aria-sort");
    th.setAttribute("aria-sort", direction);
    sortModelTableBy(table, th, direction, {animate: true});
    const status = byId("tableSortStatus");
    if (status) {
        const dirText = direction === "ascending" ? "tăng dần" : "giảm dần";
        status.textContent = "Đã sắp xếp theo " + button.textContent.trim() + ", " + dirText + ", " + table.tBodies[0].rows.length + " mô hình.";
    }
}

function initModelTableSorting() {
    const table = byId("modelTable");
    if (!table) return;
    table.addEventListener("command", event => {
        if (event.command !== "--sort" || !event.source) return;
        handleTableSortTrigger(table, event.source);
    });
    const hasInvoker = typeof HTMLButtonElement !== "undefined" && ("commandForElement" in HTMLButtonElement.prototype);
    if (!hasInvoker) {
        table.tHead?.addEventListener("click", event => {
            const btn = event.target.closest?.('button[command="--sort"]');
            if (btn) handleTableSortTrigger(table, btn);
        });
    }
}

async function loadModelStats(key, version) {
    const status = byId("modelStatus");
    const table = byId("modelTable");
    const body = table.tBodies[0];
    const chart = byId("modelChart");
    const brief = byId("activeModelBrief");
    const badge = byId("modelCountBadge");

    body.replaceChildren();
    table.hidden = true;
    if (chart) chart.hidden = true;
    byId("treeSection").hidden = true;
    byId("treeSection").open = false;
    status.textContent = "Đang tải mô hình…";
    if (brief) brief.textContent = "Đang tải…";
    byId("waitNodeModel").textContent = "Đang tải…";

    try {
        const data = await fetchJson("/api/model_stats/" + key);
        if (version !== selection) return;
        currentModelData = data;
        currentTreeFilter = "all";
        for (const btn of byId("treeFilterGroup")?.querySelectorAll?.("button") || []) {
            btn.setAttribute("aria-pressed", String(btn.dataset.treeFilter === "all"));
        }

        const chosen = data.stats.find(m => m.name === data.selected_model_name);
        status.textContent = "Mô hình đã chọn theo F1 CV · " + data.selected_model_name +
            (chosen?.f1 != null ? (" (" + numberFormat.format(chosen.f1) + " ± " + numberFormat.format(chosen.cv_std) + "%)") : "");
        if (brief) {
            brief.textContent = data.selected_model_name + (chosen?.f1 != null ? (" · F1 " + numberFormat.format(chosen.f1) + "%") : "");
        }
        byId("waitNodeModel").textContent = SHORT_MODEL_NAMES[data.selected_model_name] || data.selected_model_name;
        if (badge) {
            badge.textContent = String(data.stats.length);
            badge.hidden = false;
        }

        renderModelChart(data, currentChartMetric);

        for (const model of data.stats) {
            const row = make("tr");
            row.dataset.model = model.name;
            row.addEventListener("pointerenter", () => setLinkedModelHighlight(model.name));
            row.addEventListener("pointerleave", () => setLinkedModelHighlight(null));
            const isChosen = model.name === data.selected_model_name;
            if (isChosen) row.className = "chosen";

            const nameTd = make("td");
            nameTd.dataset.value = model.name;
            nameTd.append(model.name);
            if (isChosen) nameTd.append(make("span", "Đang dùng", "model-badge"));
            row.append(nameTd);

            const f1Td = make("td");
            f1Td.dataset.value = model.f1 == null ? "" : String(model.f1);
            const f1 = make("div", undefined, "f1-cell");
            if (model.f1 != null) {
                const meter = make("meter");
                meter.max = 100;
                meter.value = model.f1;
                meter.setAttribute("aria-hidden", "true");
                f1.append(meter, numberFormat.format(model.f1) + " ± " + numberFormat.format(model.cv_std));
            } else {
                f1.textContent = "—";
            }
            f1Td.append(f1);
            row.append(f1Td);

            for (const metric of ["accuracy", "precision", "recall", "roc_auc"]) {
                const td = make("td", model[metric] == null ? "—" : numberFormat.format(model[metric]));
                td.dataset.value = model[metric] == null ? "" : String(model[metric]);
                row.append(td);
            }
            body.append(row);
        }

        const sortedHeader = table.tHead.querySelector("th[aria-sort]");
        if (sortedHeader) sortModelTableBy(table, sortedHeader, sortedHeader.getAttribute("aria-sort"), {animate: false});

        table.hidden = false;
        byId("treeRules").textContent = data.tree_rules;
        renderTreeCards(data.tree_rules, "all");
        byId("treeSection").hidden = !data.tree_rules;
    } catch (error) {
        if (version === selection) {
            currentModelData = null;
            status.textContent = error.fields?.model || "Chưa tải được thông tin mô hình.";
            if (brief) brief.textContent = "Chưa có artifact mô hình";
            byId("waitNodeModel").textContent = "Chưa có mô hình";
        }
    }
}

/* ===== Interactive History (parse SQLite features + one-click reload) ===== */
function parseStoredFeatures(raw) {
    if (!raw || typeof raw !== "string") return null;
    const text = raw.trim();
    if (!text.startsWith("{") || !text.endsWith("}")) return null;
    const result = {};
    const pairRe = /['"]([a-zA-Z0-9_]+)['"]\s*:\s*(None|-?\d+(?:\.\d+)?)/g;
    let found = false;
    let match;
    while ((match = pairRe.exec(text)) !== null) {
        found = true;
        result[match[1]] = match[2] === "None" ? null : Number(match[2]);
    }
    return found ? result : null;
}

function formatLocalTimestamp(utcStr) {
    if (!utcStr) return {local: "—", utc: ""};
    const iso = utcStr.includes("T") ? utcStr : utcStr.replace(" ", "T") + "Z";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return {local: utcStr, utc: ""};
    return {
        local: new Intl.DateTimeFormat("vi-VN", {
            hour: "2-digit", minute: "2-digit", second: "2-digit",
            day: "2-digit", month: "2-digit", year: "numeric",
        }).format(date),
        utc: utcStr + " UTC",
    };
}

async function loadHistory() {
    const requestId = ++historyRequest;
    const body = byId("historyBody");
    const badge = byId("historyCountBadge");
    if (!body) return;

    function showMessage(text) {
        const row = make("tr");
        const cell = make("td", text);
        cell.colSpan = 6;
        row.append(cell);
        body.replaceChildren(row);
    }

    try {
        const rows = await fetchJson("/api/history");
        if (requestId !== historyRequest) return;
        body.replaceChildren();
        if (badge) {
            badge.textContent = String(rows.length);
            badge.hidden = rows.length === 0;
        }
        if (!rows.length) showMessage("Chưa có lượt suy luận nào được lưu.");

        for (const [id, diseaseKey, featuresRaw, score, , , time] of rows) {
            const row = make("tr");
            const parsed = parseStoredFeatures(featuresRaw);

            const featCell = make("td");
            const chips = make("div", undefined, "history-chips");
            if (parsed) {
                for (const [k, v] of Object.entries(parsed)) {
                    chips.append(make("span", k + ": " + (v === null ? "—" : numberFormat.format(v)), "history-chip" + (v === null ? " is-null" : "")));
                }
            } else {
                chips.append(make("span", "—", "history-chip"));
            }
            featCell.append(chips);

            const scoreCell = make("td");
            const scoreWrap = make("span", undefined, "history-score");
            const dotCls = score == null ? "" : (score >= 0.7 ? " is-high" : (score >= 0.5 ? " is-med" : ""));
            scoreWrap.append(make("span", undefined, "history-dot" + dotCls), score == null ? "—" : scoreFormat.format(score));
            scoreCell.append(scoreWrap);

            const timeCell = make("td");
            const formatted = formatLocalTimestamp(time);
            const timeWrap = make("div", undefined, "history-time");
            timeWrap.append(make("span", formatted.local));
            if (formatted.utc) timeWrap.append(make("small", formatted.utc));
            timeCell.append(timeWrap);

            const actionCell = make("td");
            if (parsed && diseases[diseaseKey]) {
                const reloadBtn = make("button", "Nạp lại", "reload-btn");
                reloadBtn.type = "button";
                reloadBtn.addEventListener("click", () => {
                    if (diseaseKey !== currentDisease) selectDisease(diseaseKey, {transition: false});
                    if (!showAllViews && currentView !== "workspace") switchView("workspace");
                    fillFormInputs(parsed);
                    updatePresetHighlight(null);
                    showToast("Đã nạp lại lượt #" + id + " (" + diseases[diseaseKey].name + ").");
                    if (liveAutoRun) {
                        scheduleLiveDiagnosis();
                    } else {
                        byId("diagnosisForm")?.querySelector?.('input[type="number"]')?.focus();
                    }
                });
                actionCell.append(reloadBtn);
            } else {
                actionCell.textContent = "—";
            }

            row.append(
                make("td", "#" + id),
                make("td", diseases[diseaseKey]?.name || diseaseKey),
                featCell,
                scoreCell,
                timeCell,
                actionCell
            );
            body.append(row);
        }
    } catch {
        if (requestId === historyRequest) showMessage("Chưa đọc được lịch sử.");
    }
}

/* ===== V2-03 Direct Booking & Appointment Lookup (SQLite, UTC+7) ===== */
const VN_TIME_ZONE = "Asia/Ho_Chi_Minh";

function formatVietnamSlotTime(isoString) {
    if (!isoString || typeof isoString !== "string") {
        return {dateLabel: "—", timeLabel: "—", fullLabel: "—", iso: ""};
    }
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) {
        return {dateLabel: isoString, timeLabel: "", fullLabel: isoString, iso: isoString};
    }
    const dateLabel = new Intl.DateTimeFormat("vi-VN", {
        timeZone: VN_TIME_ZONE,
        weekday: "short",
        day: "2-digit",
        month: "2-digit",
        year: "numeric",
    }).format(date);
    const timeLabel = new Intl.DateTimeFormat("vi-VN", {
        timeZone: VN_TIME_ZONE,
        hour: "2-digit",
        minute: "2-digit",
        hourCycle: "h23",
    }).format(date);
    return {
        dateLabel,
        timeLabel,
        fullLabel: timeLabel + " · " + dateLabel + " (UTC+7)",
        iso: isoString,
    };
}

function setExpertsStatus(message) {
    const el = byId("expertsStatus");
    if (el) el.textContent = message;
}

function showBookingNotice(title, detail, kind = "conflict") {
    const box = byId("bookingConflictNotice");
    if (!box) return;
    box.className = "booking-alert " + (kind === "not-found" ? "is-not-found" : "is-conflict");
    box.replaceChildren(
        make("strong", title),
        make("span", detail)
    );
    box.hidden = false;
}

function clearBookingNotice() {
    const box = byId("bookingConflictNotice");
    if (!box) return;
    box.replaceChildren();
    box.hidden = true;
}

function syncBookingResultVisibility() {
    const resultPanel = byId("bookingResultPanel");
    if (!resultPanel) return;
    resultPanel.hidden = !hasConfirmedBooking && pendingSlot != null;
}

function hideBookingReview() {
    const box = byId("bookingReviewBox");
    if (box) box.hidden = true;
    syncBookingResultVisibility();
}

function syncExpertSelectionUi() {
    const list = byId("expertList");
    if (!list) return;
    for (const btn of list.children || []) {
        if (btn.dataset?.expertId != null) {
            btn.setAttribute("aria-pressed", String(Number(btn.dataset.expertId) === selectedExpertId));
        }
    }
}

function syncSlotSelectionUi() {
    const list = byId("expertSlotList");
    if (!list) return;
    for (const btn of list.children || []) {
        if (btn.dataset?.slotId != null) {
            btn.setAttribute("aria-pressed", String(pendingSlot != null && Number(btn.dataset.slotId) === pendingSlot.id));
        }
    }
}

function renderExperts() {
    const list = byId("expertList");
    if (!list) return;
    list.replaceChildren();
    if (!expertsCatalog.length) {
        list.append(make("p", "Hiện chưa có chuyên gia mẫu nào trong cơ sở dữ liệu.", "experts-placeholder"));
        return;
    }
    for (const expert of expertsCatalog) {
        const card = make("button", undefined, "expert-card");
        card.type = "button";
        card.dataset.expertId = String(expert.id);
        card.setAttribute("aria-pressed", String(expert.id === selectedExpertId));

        const main = make("span", undefined, "expert-card-main");
        main.append(
            make("span", expert.name, "expert-card-name"),
            make("span", expert.specialty, "expert-card-specialty")
        );
        card.append(main, make("span", "Demo", "expert-demo-tag"));
        card.addEventListener("click", () => selectExpert(expert.id));
        list.append(card);
    }
}

async function loadExperts({forceRefresh = false} = {}) {
    if (forceRefresh && bookingInFlight) return false;
    const list = byId("expertList");
    if (!list) return false;
    const reqId = ++expertsRequest;
    expertsLoading = true;
    if (forceRefresh) {
        clearBookingNotice();
    }
    if (!expertsLoaded || forceRefresh) {
        list.replaceChildren(make("p", "Đang tải danh sách chuyên gia mẫu…", "experts-placeholder"));
    }
    try {
        const rows = await fetchJson("/api/experts");
        if (reqId !== expertsRequest) return false;
        expertsCatalog = Array.isArray(rows) ? rows : [];
        expertsLoaded = true;
        renderExperts();
        const stillSelected = expertsCatalog.find(item => item.id === selectedExpertId);
        if (stillSelected && forceRefresh) {
            return await loadExpertSlots(stillSelected.id);
        }
        if (!stillSelected) {
            selectedExpertId = null;
            currentExpertSlots = [];
            pendingSlot = null;
            hideBookingReview();
            const meta = byId("selectedExpertMeta");
            if (meta) {
                meta.textContent = "";
                meta.hidden = true;
            }
            const slotList = byId("expertSlotList");
            if (slotList) {
                slotList.replaceChildren(make(
                    "p",
                    "Chọn một chuyên gia ở trên để xem các khung giờ còn trống theo giờ Việt Nam (UTC+7).",
                    "experts-placeholder"
                ));
            }
            setExpertsStatus("Đã tải " + expertsCatalog.length + " chuyên gia mẫu. Chọn một chuyên gia để xem khung giờ trống (UTC+7).");
        }
        return true;
    } catch {
        if (reqId !== expertsRequest) return false;
        list.replaceChildren(make("p", "Chưa tải được danh sách chuyên gia mẫu. Bấm Làm mới để thử lại.", "experts-placeholder"));
        setExpertsStatus("Không tải được danh sách chuyên gia từ máy chủ.");
        return false;
    } finally {
        if (reqId === expertsRequest) expertsLoading = false;
    }
}

function selectExpert(expertId) {
    if (bookingInFlight) return;
    const expert = expertsCatalog.find(item => item.id === expertId);
    if (!expert) return;
    selectedExpertId = expert.id;
    pendingSlot = null;
    hideBookingReview();
    clearBookingNotice();
    syncExpertSelectionUi();
    const meta = byId("selectedExpertMeta");
    if (meta) {
        meta.textContent = expert.name + " · " + expert.specialty;
        meta.hidden = false;
    }
    return loadExpertSlots(expert.id);
}

function renderExpertSlots(expert, slots) {
    const container = byId("expertSlotList");
    if (!container) return;
    container.replaceChildren();
    if (!slots.length) {
        const empty = make("div", undefined, "slot-empty-state");
        empty.append(
            make("strong", "Hiện chưa có khung giờ trống"),
            make("p", expert.name + " hiện không còn khung giờ trống nào. Vui lòng chọn chuyên gia khác hoặc bấm Làm mới.")
        );
        container.append(empty);
        return;
    }
    for (const slot of slots) {
        const formatted = formatVietnamSlotTime(slot.starts_at);
        const btn = make("button", undefined, "slot-btn");
        btn.type = "button";
        btn.dataset.slotId = String(slot.id);
        btn.dataset.startsAt = slot.starts_at;
        btn.setAttribute("aria-pressed", String(pendingSlot != null && pendingSlot.id === slot.id));

        const top = make("span", undefined, "slot-btn-top");
        top.append(
            make("span", formatted.timeLabel, "slot-time"),
            make("span", "UTC+7", "slot-tz")
        );
        btn.append(top, make("span", formatted.dateLabel, "slot-date"));
        btn.addEventListener("click", () => selectSlot(slot));
        container.append(btn);
    }
}

async function loadExpertSlots(expertId, {preserveStatus = false} = {}) {
    const container = byId("expertSlotList");
    const expert = expertsCatalog.find(item => item.id === expertId);
    if (!container || !expert || selectedExpertId !== expertId) return false;
    const reqId = ++slotsRequest;
    container.replaceChildren(make("p", "Đang tải khung giờ còn trống…", "experts-placeholder"));
    try {
        const slots = await fetchJson("/api/experts/" + encodeURIComponent(expertId) + "/slots");
        if (reqId !== slotsRequest || selectedExpertId !== expertId) return false;
        currentExpertSlots = Array.isArray(slots) ? slots : [];
        if (pendingSlot && !currentExpertSlots.some(item => item.id === pendingSlot.id)) {
            pendingSlot = null;
            hideBookingReview();
        }
        renderExpertSlots(expert, currentExpertSlots);
        if (!preserveStatus) {
            setExpertsStatus(currentExpertSlots.length
                ? (expert.name + " hiện có " + currentExpertSlots.length + " khung giờ trống (UTC+7). Chọn một khung giờ để kiểm tra trước khi xác nhận.")
                : (expert.name + " hiện không có khung giờ trống nào."));
        }
        return true;
    } catch (error) {
        if (reqId !== slotsRequest || selectedExpertId !== expertId) return false;
        currentExpertSlots = [];
        container.replaceChildren(make(
            "p",
            error?.fields?.expert_id || "Chưa tải được khung giờ trống. Vui lòng thử lại.",
            "experts-placeholder"
        ));
        if (!preserveStatus) {
            setExpertsStatus("Không tải được khung giờ trống của chuyên gia đã chọn.");
        }
        return false;
    }
}

function selectSlot(slot) {
    if (bookingInFlight) return;
    const expert = expertsCatalog.find(item => item.id === selectedExpertId);
    if (!expert || !slot) return;
    pendingSlot = slot;
    clearBookingNotice();
    syncSlotSelectionUi();
    syncBookingResultVisibility();

    const formatted = formatVietnamSlotTime(slot.starts_at);
    const nameEl = byId("reviewExpertName");
    const specEl = byId("reviewExpertSpecialty");
    const timeEl = byId("reviewSlotTime");
    const isoEl = byId("reviewSlotIso");
    const reviewBox = byId("bookingReviewBox");
    if (nameEl) nameEl.textContent = expert.name;
    if (specEl) specEl.textContent = expert.specialty;
    if (timeEl) timeEl.textContent = formatted.fullLabel;
    if (isoEl) isoEl.textContent = formatted.iso;
    if (reviewBox) reviewBox.hidden = false;

    setExpertsStatus("Đang xem lại khung giờ " + formatted.fullLabel + " với " + expert.name + ". Bấm Xác nhận đặt lịch để tạo mã hẹn.");
}

function cancelSlotSelection() {
    if (bookingInFlight) return;
    const prevSlotId = pendingSlot?.id;
    pendingSlot = null;
    hideBookingReview();
    syncSlotSelectionUi();
    setExpertsStatus("Đã hủy chọn khung giờ. Bạn có thể chọn khung giờ khác.");

    const slotList = byId("expertSlotList");
    const slotButtons = Array.from(slotList?.children || []).filter(el => el?.dataset?.slotId != null);
    const targetBtn = slotButtons.find(el => Number(el.dataset.slotId) === prevSlotId) || slotButtons[0];
    if (targetBtn) {
        targetBtn.focus?.();
    } else {
        byId("expertsTitle")?.focus?.();
    }
}

function renderAppointmentCard(appointment, {badgeText, codeElementId, includeQuickLookup = false}) {
    const card = make("div", undefined, "booking-confirm-card");
    const top = make("div", undefined, "booking-confirm-top");
    top.append(make("span", badgeText, "booking-confirmed-badge"));
    card.append(top);

    const codeRow = make("div", undefined, "booking-code-row");
    const codeGroup = make("div", undefined, "booking-code-group");
    codeGroup.append(make("span", "Mã hẹn", "booking-code-label"));
    const codeEl = make("code", appointment.code, "booking-code");
    codeEl.id = codeElementId;
    codeGroup.append(codeEl);

    const actions = make("div", undefined, "booking-code-actions");
    const copyWrap = make("span", undefined, "copy-wrap");
    const copyBtn = make("button", undefined, "copy-btn");
    copyBtn.type = "button";
    copyBtn.setAttribute("command", "--copy");
    copyBtn.setAttribute("commandfor", codeElementId);
    const iconCopy = make("span", "⧉", "icon-copy");
    const iconCheck = make("span", "✓", "icon-check");
    iconCopy.setAttribute("aria-hidden", "true");
    iconCheck.setAttribute("aria-hidden", "true");
    const visibleLabel = make("span", "Sao chép mã");
    const srCode = make("span", " " + appointment.code, "visually-hidden");
    copyBtn.append(iconCopy, iconCheck, visibleLabel, srCode);
    const copyTip = make("span", "", "copy-tip");
    copyTip.setAttribute("role", "status");
    copyWrap.append(copyBtn, copyTip);
    actions.append(copyWrap);

    if (includeQuickLookup) {
        const lookupQuickBtn = make("button", "Tra cứu mã này", "ghost-btn");
        lookupQuickBtn.type = "button";
        lookupQuickBtn.id = "fillLookupCodeBtn";
        lookupQuickBtn.addEventListener("click", () => {
            const input = byId("lookupCodeInput");
            if (input) input.value = appointment.code;
            lookupAppointment(appointment.code);
        });
        actions.append(lookupQuickBtn);
    }

    codeRow.append(codeGroup, actions);
    card.append(codeRow);

    const slotTime = formatVietnamSlotTime(appointment.starts_at);
    const createdTime = formatVietnamSlotTime(appointment.created_at);
    const meta = make("dl", undefined, "booking-meta-list");
    const rows = [
        ["Chuyên gia", appointment.expert_name || ("#" + appointment.expert_id), ""],
        ["Chuyên khoa", appointment.specialty || "—", ""],
        ["Thời gian (UTC+7)", slotTime.fullLabel, slotTime.iso],
        ["Thời điểm xác nhận", createdTime.fullLabel, ""],
    ];
    for (const [label, value, sub] of rows) {
        const item = make("div");
        const dd = make("dd");
        dd.append(make("span", value));
        if (sub) dd.append(make("small", sub, "booking-iso-meta"));
        item.append(make("dt", label), dd);
        meta.append(item);
    }
    card.append(meta);
    return card;
}

async function confirmBooking() {
    if (!pendingSlot || bookingInFlight) return;
    const targetSlot = pendingSlot;
    const targetExpertId = selectedExpertId;
    const confirmBtn = byId("confirmBookingBtn");
    const cancelBtn = byId("cancelBookingBtn");
    const refreshBtn = byId("refreshExpertsBtn");

    bookingInFlight = true;
    clearBookingNotice();
    if (confirmBtn) {
        confirmBtn.disabled = true;
        confirmBtn.textContent = "Đang xác nhận…";
    }
    if (cancelBtn) cancelBtn.disabled = true;
    if (refreshBtn) refreshBtn.disabled = true;

    try {
        const appointment = await fetchJson("/api/appointments", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({slot_id: targetSlot.id}),
        });
        hasConfirmedBooking = true;
        pendingSlot = null;
        hideBookingReview();
        const resultPanel = byId("bookingResultPanel");
        if (resultPanel) {
            resultPanel.replaceChildren(renderAppointmentCard(appointment, {
                badgeText: "Đã xác nhận lịch hẹn mẫu",
                codeElementId: "bookingCodeValue",
                includeQuickLookup: true,
            }));
            resultPanel.hidden = false;
            resultPanel.focus?.();
        }
        setExpertsStatus("Đặt lịch mẫu thành công. Mã hẹn của bạn là " + appointment.code + ".");
        showToast("Đã xác nhận lịch hẹn · Mã: " + appointment.code);
        await loadExpertSlots(targetExpertId, {preserveStatus: true});
    } catch (error) {
        if (error?.status === 409) {
            pendingSlot = null;
            hideBookingReview();
            showBookingNotice(
                "Khung giờ vừa có người đặt (409)",
                error.fields?.slot_id || "Khung giờ này vừa được đặt bởi người khác. Danh sách giờ trống đã được tải lại.",
                "conflict"
            );
            byId("bookingConflictNotice")?.focus?.();
            setExpertsStatus("Khung giờ vừa bị đặt (409) — đã tải lại giờ trống mới nhất.");
            showToast("Khung giờ vừa bị đặt — đã tải lại giờ trống.");
            await loadExpertSlots(targetExpertId, {preserveStatus: true});
        } else if (error?.status === 404) {
            pendingSlot = null;
            hideBookingReview();
            showBookingNotice(
                "Khung giờ không còn tồn tại (404)",
                error.fields?.slot_id || "Không tìm thấy khung giờ đã chọn. Danh sách giờ trống đã được tải lại.",
                "conflict"
            );
            byId("bookingConflictNotice")?.focus?.();
            setExpertsStatus("Khung giờ không còn khả dụng — đã tải lại danh sách giờ trống.");
            await loadExpertSlots(targetExpertId, {preserveStatus: true});
        } else {
            const firstError = error?.fields ? Object.values(error.fields)[0] : null;
            showBookingNotice(
                "Chưa thể xác nhận đặt lịch",
                firstError || "Yêu cầu đặt lịch chưa hoàn tất. Vui lòng thử lại.",
                "conflict"
            );
            byId("bookingConflictNotice")?.focus?.();
            setExpertsStatus("Chưa thể hoàn tất đặt lịch. Vui lòng kiểm tra lại.");
        }
    } finally {
        bookingInFlight = false;
        if (confirmBtn) {
            confirmBtn.disabled = false;
            confirmBtn.textContent = "Xác nhận đặt lịch";
        }
        if (cancelBtn) cancelBtn.disabled = false;
        if (refreshBtn) refreshBtn.disabled = false;
    }
}

function setLookupError(message, {focusInput = false} = {}) {
    const input = byId("lookupCodeInput");
    const errEl = byId("lookupCodeError");
    if (errEl) {
        errEl.textContent = message;
        errEl.hidden = false;
    }
    if (input) {
        input.setAttribute("aria-invalid", "true");
        input.setAttribute("aria-describedby", "lookupCodeError");
        if (focusInput) input.focus?.();
    }
}

function clearLookupError() {
    const input = byId("lookupCodeInput");
    const errEl = byId("lookupCodeError");
    if (errEl) {
        errEl.textContent = "";
        errEl.hidden = true;
    }
    if (input) {
        input.setAttribute("aria-invalid", "false");
        input.removeAttribute("aria-describedby");
    }
}

function renderLookupNotFound(code, serverMessage) {
    const resultBox = byId("appointmentLookupResult");
    const msg = serverMessage || ('Không tìm thấy lịch hẹn với mã "' + code + '".');
    setLookupError(msg, {focusInput: true});
    if (resultBox) {
        const alertBox = make("div", undefined, "booking-alert is-not-found");
        alertBox.append(
            make("strong", "Không tìm thấy mã hẹn " + code),
            make("span", "Vui lòng kiểm tra lại từng ký tự mã hẹn đã nhận sau khi xác nhận đặt lịch.")
        );
        resultBox.replaceChildren(alertBox);
    }
}

async function lookupAppointment(rawCode) {
    const resultBox = byId("appointmentLookupResult");
    const submitBtn = byId("lookupSubmitBtn");
    const code = String(rawCode || "").trim().toUpperCase();
    if (!code) {
        setLookupError("Vui lòng nhập mã hẹn cần tra cứu.", {focusInput: true});
        return;
    }
    if (code === "." || code === "..") {
        // Prevent browser URL dot-segment normalization from escaping /api/appointments/<code>.
        ++lookupRequest;
        if (resultBox) resultBox.setAttribute("aria-busy", "false");
        if (submitBtn) submitBtn.disabled = false;
        renderLookupNotFound(code);
        return;
    }
    clearLookupError();
    const reqId = ++lookupRequest;
    if (submitBtn) submitBtn.disabled = true;
    if (resultBox) {
        resultBox.setAttribute("aria-busy", "true");
        resultBox.replaceChildren(make("p", "Đang tra cứu mã hẹn " + code + "…", "experts-placeholder"));
    }
    try {
        const appointment = await fetchJson("/api/appointments/" + encodeURIComponent(code));
        if (reqId !== lookupRequest) return;
        if (resultBox) {
            resultBox.replaceChildren(renderAppointmentCard(appointment, {
                badgeText: "Đã tìm thấy lịch hẹn",
                codeElementId: "lookupCodeValue",
                includeQuickLookup: false,
            }));
        }
    } catch (error) {
        if (reqId !== lookupRequest) return;
        if (error?.status === 404) {
            renderLookupNotFound(code, error.fields?.code);
        } else if (resultBox) {
            const alertBox = make("div", undefined, "booking-alert is-conflict");
            alertBox.append(
                make("strong", "Chưa tra cứu được mã hẹn"),
                make("span", "Không thể kết nối máy chủ tra cứu. Vui lòng thử lại.")
            );
            resultBox.replaceChildren(alertBox);
        }
    } finally {
        if (reqId === lookupRequest) {
            if (resultBox) resultBox.setAttribute("aria-busy", "false");
            if (submitBtn) submitBtn.disabled = false;
        }
    }
}

function initBookingUI() {
    byId("refreshExpertsBtn")?.addEventListener("click", async () => {
        if (bookingInFlight) return;
        const ok = await loadExperts({forceRefresh: true});
        if (ok) showToast("Đã làm mới danh sách chuyên gia và khung giờ.");
    });
    byId("confirmBookingBtn")?.addEventListener("click", () => {
        confirmBooking();
    });
    byId("cancelBookingBtn")?.addEventListener("click", () => {
        cancelSlotSelection();
    });
    byId("lookupCodeInput")?.addEventListener("input", () => {
        clearLookupError();
    });
    byId("appointmentLookupForm")?.addEventListener("submit", event => {
        event.preventDefault();
        lookupAppointment(byId("lookupCodeInput")?.value || "");
    });
}

function openDiagnosisInWorkspace(diseaseKey, inputs, trace) {
    const disease = diseases[diseaseKey];
    if (!disease) {
        switchView("workspace", {allMode: false, focusHeading: true});
        return false;
    }
    cancelPendingDiagnosis();
    whyExpanded = false;
    const techDetails = byId("techDetails");
    if (techDetails) techDetails.open = false;
    if (diseaseKey !== currentDisease) {
        selectDisease(diseaseKey, {transition: false});
    }
    fillFormInputs(inputs || {});
    updatePresetHighlight(null);
    if (trace) {
        renderTrace(trace, disease, {preserveWhy: false});
        const empty = byId("emptyState");
        const section = byId("resultSection");
        const stale = byId("staleNotice");
        if (empty) empty.hidden = true;
        if (section) {
            section.hidden = false;
            section.classList?.remove("is-stale");
        }
        if (stale) stale.hidden = true;
        setSubmitStale(false);
    }
    switchView("workspace", {
        allMode: false,
        focusHeading: !trace,
        onDone: trace ? () => {
            byId("outputTitle")?.focus?.({preventScroll: false});
        } : null,
    });
    return true;
}

async function syncAfterBooking({expertId} = {}) {
    expertsSlotsDirty = true;
    if (expertsLoaded && selectedExpertId != null && (expertId == null || selectedExpertId === expertId) && !bookingInFlight) {
        expertsSlotsDirty = false;
        return await loadExpertSlots(selectedExpertId, {preserveStatus: true});
    }
    return false;
}

function openAppointmentInExperts(code) {
    switchView("experts", {allMode: false, focusHeading: true});
    if (code) {
        const input = byId("lookupCodeInput");
        if (input) input.value = code;
        lookupAppointment(code);
    }
}

const MedicalWorkspace = {
    byId,
    make,
    numberFormat,
    scoreFormat,
    mathFormat,
    factLabels,
    DATASET_INPUT_NOTES,
    fetchJson: (...args) => fetchJson(...args),
    getDiseases: () => diseases,
    setDiseases: catalog => { if (catalog && typeof catalog === "object") diseases = catalog; },
    getExpertsCatalog: () => expertsCatalog,
    loadHistory: () => loadHistory(),
    syncAfterBooking: opts => syncAfterBooking(opts),
    openDiagnosisInWorkspace: (d, i, t) => openDiagnosisInWorkspace(d, i, t),
    openAppointmentInExperts: code => openAppointmentInExperts(code),
    navigateToHash: (hash, opts) => navigateToHash(hash, opts),
    switchView: (view, opts) => switchView(view, opts),
    formatVietnamSlotTime: iso => formatVietnamSlotTime(iso),
    cleanFieldLabel: field => cleanFieldLabel(field),
    getFieldUnit: (field, dataset) => getFieldUnit(field, dataset),
    formatFieldGuidance: (field, dataset, kind) => formatFieldGuidance(field, dataset, kind),
    showToast: msg => showToast(msg),
    prefersReducedMotion: () => prefersReducedMotion(),
};

globalThis.MedicalWorkspace = MedicalWorkspace;
if (typeof window !== "undefined") {
    window.MedicalWorkspace = MedicalWorkspace;
}

document.addEventListener("DOMContentLoaded", start);
