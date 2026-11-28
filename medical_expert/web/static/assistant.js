(() => {
    "use strict";

    const DISEASE_ORDER = ["heart", "diabetes", "liver", "kidney"];
    const FIELD_ALIASES = {
        age: ["age", "tuoi"],
        bp: ["bp", "huyet ap", "trestbps"],
        chol: ["chol", "cholesterol"],
        glucose: ["glucose", "duong huyet", "ogtt", "plas"],
        bmi: ["bmi", "chi so khoi", "mass"],
        bilirubin: ["bilirubin", "tb"],
        albumin: ["albumin", "alb"],
        creatinine: ["creatinine", "sc"],
    };
    const BOOKING_CODE_RE = /\b(LH-[A-Z0-9]{4,16})\b/i;

    const OUT_OF_SCOPE_PATTERNS = [
        "uong thuoc",
        "ke don",
        "ke toa",
        "toa thuoc",
        "don thuoc",
        "thuoc gi",
        "thuoc nao",
        "mua thuoc",
        "lieu dung",
        "lieu luong",
        "dung thuoc",
        "tiem thuoc",
        "tu van thuoc",
        "chi dinh thuoc",
        "uong insulin",
        "uong metformin",
        "uong aspirin",
        "chua benh",
        "chua tieu duong",
        "chua tim mach",
        "chua benh gan",
        "chua benh than",
        "dieu tri",
        "phac do",
        "chua khoi",
        "an kieng gi de khoi",
        "toi bi benh gi",
        "toi co bi benh",
        "chan doan giup",
        "chan doan benh",
        "ket luan lam sang",
        "cap cuu",
        "dau nguc du doi",
        "kho tho cap",
        "tu van dieu tri",
        "cho thuoc",
        "tri benh",
        "tri tieu duong",
    ];

    const OUT_OF_SCOPE_REGEXES = [
        /(?:^|[^a-z0-9])(?:toi|minh|em|bo|me|ba|ong)\s+(?:co\s+)?(?:dang\s+)?(?:bi|mac)\s+(?:benh|tieu duong|dai thao duong|tim mach|tim|gan|than|suy than|huyet ap)(?:$|[^a-z0-9])/,
    ];

    const state = {
        initialized: false,
        sessionId: 0,
        codeSeq: 0,
        busy: false,
        writing: false,
        mode: "idle",
        dx: {
            diseaseKey: null,
            fieldIndex: 0,
            values: {},
            editingFieldKey: null,
            returnToReview: false,
            lastTrace: null,
            lastInputs: null,
            lastDiseaseKey: null,
        },
        booking: {
            experts: [],
            selectedExpert: null,
            slots: [],
            pendingSlot: null,
            lastAppointment: null,
        },
    };

    function ws() {
        return globalThis.MedicalWorkspace || {};
    }

    function byId(id) {
        return ws().byId ? ws().byId(id) : document.getElementById(id);
    }

    function make(tag, text, className) {
        if (ws().make) return ws().make(tag, text, className);
        const el = document.createElement(tag);
        if (text !== undefined) el.textContent = text;
        if (className) el.className = className;
        return el;
    }

    function escapeRegExp(str) {
        return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function normalizeLower(raw) {
        return String(raw || "")
            .normalize("NFC")
            .toLowerCase()
            .replace(/\s+/g, " ")
            .trim();
    }

    function stripDiacritics(raw) {
        return String(raw || "")
            .normalize("NFD")
            .replace(/[\u0300-\u036f]/g, "")
            .replace(/đ/g, "d")
            .replace(/Đ/g, "D")
            .toLowerCase()
            .replace(/\s+/g, " ")
            .trim();
    }

    function hasWordPhrase(norm, phrase) {
        if (!norm || !phrase) return false;
        const re = new RegExp("(?:^|[^a-z0-9])" + escapeRegExp(phrase) + "(?:$|[^a-z0-9])");
        return re.test(norm);
    }

    function hasUnicodeWord(rawLower, word) {
        if (!rawLower || !word) return false;
        const re = new RegExp("(?:^|[^\\p{L}\\p{N}])" + escapeRegExp(word) + "(?:$|[^\\p{L}\\p{N}])", "u");
        return re.test(rawLower);
    }

    function isUnknownAnswer(norm) {
        if ([
            "chua biet",
            "chua biet (bo trong)",
            "chua biet bo trong",
            "khong biet",
            "ko biet",
            "k biet",
            "bo trong",
            "de trong",
            "khong co",
            "khong ro",
            "bo qua",
            "chua co",
            "chua do",
            "chua co so do",
            "null",
            "none",
            "?",
            "-",
        ].includes(norm)) {
            return true;
        }
        return /^(?:toi |minh |em )?(?:chua|khong|ko|k) (?:biet|co|ro|do)(?: a| dau| gi| so do| chi so)?$/.test(norm);
    }

    function isResetCommand(norm) {
        return [
            "menu",
            "menu chinh",
            "quay lai menu",
            "quay ve menu",
            "bat dau lai",
            "lam lai tu dau",
            "cuoc thoai moi",
            "thoat",
        ].includes(norm);
    }

    function isOutOfScopeClinicalQuestion(norm) {
        return OUT_OF_SCOPE_PATTERNS.some(pattern => hasWordPhrase(norm, pattern)) ||
            OUT_OF_SCOPE_REGEXES.some(re => re.test(norm));
    }

    function looksLikeQuestion(raw, norm) {
        if (String(raw || "").includes("?")) return true;
        return /\b(la gi|nghia la|giai thich|tai sao|vi sao|nhu the nao|don vi|quan the|gioi han|nguon|co nghia)\b/.test(norm);
    }

    function matchKnowledgeTopic(norm) {
        if (/(?:\b(?:ogtt|plas|glucose|duong huyet|luc doi)\b)/.test(norm)) return "ogtt";
        if (/(?:\b(?:phep do|phieu kham|don vi|trestbps|thalach|cholesterol|bilirubin|albumin|creatinine|ten chi so|chi so la gi)\b)/.test(norm)) {
            return "measurements";
        }
        if (/(?:\b(?:diem ho tro|xac suat|nguong 50|cong thuc|phep gop|luat mo|cf|mu|hieu chinh|ket hop)\b)/.test(norm)) {
            return "support_score";
        }
        if (/(?:\b(?:quan the|gioi han|pima|co mau|768|phu nu|phoenix|dai dien)\b)/.test(norm)) {
            return "population";
        }
        if (/(?:\b(?:trung vi|thieu du kien|null|chua biet|bo trong)\b)/.test(norm)) {
            return "missing_null";
        }
        if (/(?:\b(?:kien thuc|nguon|tai lieu|tham khao)\b)/.test(norm)) {
            return "overview";
        }
        return null;
    }

    function matchDiseaseKey(rawText, norm, {allowOrdinal = false} = {}) {
        const rawLower = normalizeLower(rawText);
        if (
            (allowOrdinal && norm === "2") ||
            ["tieu duong", "benh tieu duong", "dai thao duong", "pima", "diabetes"].some(p => hasWordPhrase(norm, p))
        ) {
            return "diabetes";
        }
        if (
            (allowOrdinal && norm === "1") ||
            ["tim mach", "benh tim", "benh tim mach", "cleveland", "heart", "nhom tim", "chi so tim", "suy luan tim", "kham tim"].some(p => hasWordPhrase(norm, p)) ||
            (hasUnicodeWord(rawLower, "tim") && (norm === "tim" || allowOrdinal))
        ) {
            return "heart";
        }
        if (
            (allowOrdinal && norm === "3") ||
            ["benh gan", "gan mat", "ilpd", "liver", "nhom gan", "chi so gan", "suy luan gan", "kham gan"].some(p => hasWordPhrase(norm, p)) ||
            (hasUnicodeWord(rawLower, "gan") && (norm === "gan" || allowOrdinal))
        ) {
            return "liver";
        }
        if (
            (allowOrdinal && norm === "4") ||
            ["benh than", "suy than", "than tiet nieu", "ckd", "kidney", "nhom than", "chi so than", "suy luan than", "kham than"].some(p => hasWordPhrase(norm, p)) ||
            hasUnicodeWord(rawLower, "thận") ||
            (hasUnicodeWord(rawLower, "than") && (norm === "than" || allowOrdinal))
        ) {
            return "kidney";
        }
        return null;
    }

    function matchFieldInDisease(norm, disease) {
        if (!disease?.fields) return null;
        for (const field of disease.fields) {
            const aliases = FIELD_ALIASES[field.key] || [field.key];
            const cleanLabelNorm = stripDiacritics(ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label);
            if (
                aliases.some(alias => norm === alias || hasWordPhrase(norm, alias)) ||
                (cleanLabelNorm && hasWordPhrase(norm, cleanLabelNorm))
            ) {
                return field;
            }
        }
        return null;
    }

    function extractInlineEditValue(remainder, field, disease) {
        if (!remainder || !field) return null;
        const aliases = [
            ...(FIELD_ALIASES[field.key] || [field.key]),
            stripDiacritics(ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label),
        ].filter(Boolean).sort((a, b) => b.length - a.length);

        let rest = remainder;
        for (const alias of aliases) {
            const re = new RegExp("(?:^|[^a-z0-9])" + escapeRegExp(alias) + "(?:$|[^a-z0-9])");
            const hit = re.exec(rest);
            if (hit) {
                rest = rest.slice(hit.index + hit[0].length).trim();
                break;
            }
        }
        rest = rest.replace(/^(?:=|la|thanh|sang|ve)\s*/i, "").trim();
        if (!rest) return null;
        if (/^[+-]?\d+(?:[.,]\d+)?$/.test(rest) || isUnknownAnswer(rest)) {
            return rest;
        }
        return null;
    }

    function parseEditIntent(norm, disease) {
        if (/(?:\b(?:nhom benh|benh khac|doi y|doi lich|doi gio|khung gio|chuyen gia|bac si)\b)/.test(norm)) {
            return null;
        }
        const verbMatch = norm.match(/^(sua|chinh sua|chinh|doi|cap nhat|nhap lai)\b/);
        if (!verbMatch) return null;
        const verb = verbMatch[1];
        const remainder = norm.slice(verb.length).replace(/^(?:\s+lai\b)?(?:\s+chi so\b)?/, "").trim();
        const rawRemainder = norm.slice(verb.length).trim();

        const isExplicitGeneric = !rawRemainder ||
            /^(?:lai|chi so|lai chi so|chi so da nhap|gia tri|gia tri da nhap)$/.test(rawRemainder);
        if (isExplicitGeneric) {
            if (verb === "doi" && !/^(?:chi so|lai chi so|chi so da nhap|gia tri|gia tri da nhap)$/.test(rawRemainder)) {
                return null;
            }
            return {field: null, inlineValue: null};
        }

        const field = matchFieldInDisease(remainder || rawRemainder, disease);
        if (verb === "doi" && !field) {
            return null;
        }
        const inlineValue = field ? extractInlineEditValue(remainder || rawRemainder, field, disease) : null;
        return {field, inlineValue};
    }

    function getFieldNote(field, dataset) {
        const label = String(field?.label || "");
        if (dataset === "pima" && field.key === "glucose") {
            return "Glucose huyết tương 2 giờ OGTT (đơn vị cột nguồn chưa được xác minh; tránh nhầm với đường huyết lúc đói).";
        }
        if (dataset === "ilpd" && (field.key === "bilirubin" || field.key === "albumin")) {
            return "Đơn vị cột nguồn trong tập ILPD chưa được xác minh.";
        }
        if (dataset === "ckd" && field.key === "bp") {
            return "Đơn vị mmHg; tài liệu nguồn CKD chưa rõ tâm thu hay tâm trương (chỉ dùng cho ML).";
        }
        if (/chưa (?:xác minh|rõ)/i.test(label)) {
            return label;
        }
        return "";
    }

    function formatRangeWithUnit(field, dataset) {
        const fmt = ws().numberFormat || new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 2});
        const unit = ws().getFieldUnit ? ws().getFieldUnit(field, dataset) : "";
        const range = fmt.format(field.min) + " – " + fmt.format(field.max);
        return unit ? (range + " " + unit) : range;
    }

    function formatInputValue(field, value, dataset) {
        if (value === null || value === undefined) return "Chưa biết (null)";
        const fmt = ws().numberFormat || new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 2});
        const unit = ws().getFieldUnit ? ws().getFieldUnit(field, dataset) : "";
        return fmt.format(value) + (unit ? (" " + unit) : "");
    }

    function parseAndValidateField(raw, field, dataset) {
        const cleaned = String(raw || "").trim();
        const label = ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label;
        const rangeText = formatRangeWithUnit(field, dataset);
        if (!/^[+-]?\d+(?:[.,]\d+)?$/.test(cleaned)) {
            const typeHint = field.key === "age" ? "số nguyên" : "số hợp lệ";
            return {
                ok: false,
                reason: "badInput",
                message: 'Giá trị "' + cleaned + '" chưa phải là ' + typeHint + " cho " + label +
                    ". Vui lòng nhập trong khoảng " + rangeText + ' hoặc chọn "Chưa biết". Chưa ghi lịch sử.',
            };
        }
        const num = Number(cleaned.replace(",", "."));
        if (!Number.isFinite(num)) {
            return {
                ok: false,
                reason: "badInput",
                message: label + " phải là số hữu hạn trong khoảng " + rangeText + ' hoặc chọn "Chưa biết". Chưa ghi lịch sử.',
            };
        }
        if (field.key === "age" && !Number.isInteger(num)) {
            return {
                ok: false,
                reason: "integer",
                message: label + " (" + cleaned + ") phải là số nguyên từ " + rangeText +
                    '. Vui lòng nhập số nguyên hợp lệ hoặc chọn "Chưa biết". Chưa ghi lịch sử.',
            };
        }
        if (num < field.min || num > field.max) {
            let extra = "";
            if (dataset === "pima" && (field.key === "glucose" || field.key === "bmi") && num === 0) {
                extra = " (Trong tập Pima, giá trị 0 là sentinel thiếu dữ liệu — hãy chọn Chưa biết nếu không có số đo.)";
            }
            return {
                ok: false,
                reason: "range",
                message: "Giá trị " + cleaned + " nằm ngoài miền hợp lệ của " + label + " (" + rangeText + ")." +
                    extra + ' Chưa ghi lịch sử — vui lòng nhập lại trong khoảng này hoặc chọn "Chưa biết".',
            };
        }
        return {ok: true, value: num};
    }

    function makeAnchorLink(href, label) {
        const a = make("a", label, "assistant-inline-link");
        a.href = href;
        a.dataset.assistantAnchor = href;
        a.addEventListener("click", event => {
            event.preventDefault();
            ws().navigateToHash?.(href, {focusHeading: true});
        });
        return a;
    }

    function setBusy(isBusy, {writing = false} = {}) {
        state.busy = Boolean(isBusy);
        state.writing = state.busy && writing;
        const sendBtn = byId("assistantSendBtn");
        const input = byId("assistantInput");
        const log = byId("assistantMessages");
        const resetBtn = byId("assistantResetBtn");
        if (resetBtn) resetBtn.disabled = state.writing;
        if (sendBtn) {
            sendBtn.disabled = state.busy;
            sendBtn.textContent = state.busy ? "Đang xử lý…" : "Gửi";
        }
        if (input) {
            input.readOnly = state.busy;
            input.setAttribute?.("aria-disabled", String(state.busy));
        }
        if (log) log.setAttribute("aria-busy", String(state.busy));
        for (const btn of byId("assistantQuickReplies")?.children || []) {
            if (btn && typeof btn === "object") btn.disabled = state.busy;
        }
        for (const id of ["assistantStartDxBtn", "assistantStartBookBtn", "assistantStartLookupBtn"]) {
            const btn = byId(id);
            if (btn) btn.disabled = state.busy;
        }
        for (const btn of byId("assistantContextSummary")?.querySelectorAll?.(".assistant-mini-edit") || []) {
            if (btn && typeof btn === "object") btn.disabled = state.busy;
        }
    }

    function setModeBadge(text) {
        const badge = byId("assistantModeBadge");
        if (badge) badge.textContent = text;
    }

    function setInputHint(text) {
        const hint = byId("assistantInputHint");
        if (hint) hint.textContent = text;
    }

    function scrollTranscriptToBottom() {
        const container = byId("assistantMessages");
        if (!container) return;
        if (typeof container.scrollHeight === "number") {
            container.scrollTop = container.scrollHeight;
        }
    }

    function appendMessage(role, paragraphs, {extraNode = null, urgent = false, isInitial = false} = {}) {
        const container = byId("assistantMessages");
        if (!container) return null;

        const article = make("article", undefined, "assistant-msg " + (role === "user" ? "is-user" : "is-bot") + (isInitial ? " assistant-msg-anchor" : ""));
        const meta = make("div", undefined, "assistant-msg-meta");
        meta.append(make("span", role === "user" ? "Bạn" : "Trợ lý", "assistant-msg-author"));
        article.append(meta);

        const bubble = make("div", undefined, "assistant-bubble" + (urgent ? " is-urgent" : ""));
        if (urgent) bubble.setAttribute("role", "alert");

        const lines = Array.isArray(paragraphs) ? paragraphs : (paragraphs ? [paragraphs] : []);
        for (const line of lines) {
            if (typeof line === "string" && line) {
                bubble.append(make("p", line));
            } else if (line && typeof line === "object") {
                bubble.append(line);
            }
        }
        if (extraNode) bubble.append(extraNode);

        article.append(bubble);
        container.append(article);
        scrollTranscriptToBottom();
        return article;
    }

    function setQuickReplies(items) {
        const bar = byId("assistantQuickReplies");
        if (!bar) return;
        bar.replaceChildren();
        for (const item of items || []) {
            const btn = make("button", item.label, "assistant-chip" + (item.primary ? " is-primary" : "") + (item.danger ? " is-cancel" : ""));
            btn.type = "button";
            btn.disabled = state.busy;
            btn.dataset.assistantAction = item.action;
            if (item.value !== undefined) btn.dataset.assistantValue = String(item.value);
            btn.addEventListener("click", () => {
                handleAction(item.action, item.value, item.userText || item.label);
            });
            bar.append(btn);
        }
    }

    function updateContextSidebar() {
        const box = byId("assistantContextSummary");
        if (!box) return;
        box.replaceChildren();

        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        if (state.mode.startsWith("dx_") && state.dx.diseaseKey && catalog[state.dx.diseaseKey]) {
            const disease = catalog[state.dx.diseaseKey];
            const head = make("div", undefined, "assistant-ctx-head");
            head.append(
                make("span", "Luồng 1 · Chỉ số & Suy luận", "assistant-ctx-tag"),
                make("strong", disease.name + " (" + disease.dataset.toUpperCase() + ")")
            );
            box.append(head);

            const list = make("dl", undefined, "assistant-ctx-list");
            for (const field of disease.fields) {
                const row = make("div");
                const hasVal = Object.prototype.hasOwnProperty.call(state.dx.values, field.key);
                const valText = hasVal
                    ? formatInputValue(field, state.dx.values[field.key], disease.dataset)
                    : "Chưa nhập";
                const dt = make("dt", ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label);
                const dd = make("dd");
                dd.append(make("span", valText, !hasVal ? "is-pending" : (state.dx.values[field.key] === null ? "is-unknown" : "")));
                if (hasVal && !state.busy) {
                    const editBtn = make("button", "Sửa", "assistant-mini-edit");
                    editBtn.type = "button";
                    editBtn.setAttribute("aria-label", "Sửa " + (ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label));
                    editBtn.addEventListener("click", () => {
                        handleAction("dx_pick_edit_field", field.key, "Sửa " + (ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label));
                    });
                    dd.append(editBtn);
                }
                row.append(dt, dd);
                list.append(row);
            }
            box.append(list);

            if (state.dx.lastTrace && state.dx.lastDiseaseKey === state.dx.diseaseKey) {
                const fmt = ws().scoreFormat || new Intl.NumberFormat("vi-VN", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1});
                const summary = make("p", "Lượt gần nhất: ML " + fmt.format(state.dx.lastTrace.ml.score) +
                    " · Kết hợp " + fmt.format(state.dx.lastTrace.result.combined_score), "assistant-ctx-foot");
                box.append(summary);
            }
            return;
        }

        if (state.mode.startsWith("book_")) {
            const head = make("div", undefined, "assistant-ctx-head");
            head.append(
                make("span", "Luồng 2 · Đặt lịch demo", "assistant-ctx-tag"),
                make("strong", state.booking.selectedExpert ? state.booking.selectedExpert.name : "Đang chọn chuyên gia")
            );
            box.append(head);

            const list = make("dl", undefined, "assistant-ctx-list");
            if (state.booking.selectedExpert) {
                const r1 = make("div");
                r1.append(make("dt", "Chuyên khoa"), make("dd", state.booking.selectedExpert.specialty));
                list.append(r1);
            }
            if (state.booking.pendingSlot) {
                const formatted = ws().formatVietnamSlotTime(state.booking.pendingSlot.starts_at);
                const r2 = make("div");
                r2.append(make("dt", "Giờ chờ xác nhận"), make("dd", formatted.fullLabel));
                list.append(r2);
            }
            if (state.booking.lastAppointment) {
                const r3 = make("div");
                r3.append(make("dt", "Mã hẹn gần nhất"), make("dd", state.booking.lastAppointment.code));
                list.append(r3);
            }
            if (list.children.length) {
                box.append(list);
            } else {
                box.append(make("p", "Chọn chuyên gia và khung giờ UTC+7, sau đó xác nhận tường minh để nhận mã hẹn.", "assistant-side-empty"));
            }
            return;
        }

        if (state.mode === "lookup_code") {
            const head = make("div", undefined, "assistant-ctx-head");
            head.append(
                make("span", "Tra cứu mã hẹn", "assistant-ctx-tag"),
                make("strong", "Tra cứu từ SQLite")
            );
            box.append(head, make("p", "Nhập mã dạng LH-XXXXXXXX đã nhận sau khi xác nhận lịch hẹn mẫu.", "assistant-side-empty"));
            return;
        }

        box.append(make("p", "Chưa chọn luồng. Chọn Nhập chỉ số & Suy luận, Đặt lịch chuyên gia mẫu hoặc hỏi kiến thức có nguồn.", "assistant-side-empty"));
    }

    async function ensureDiseasesLoaded() {
        const current = ws().getDiseases ? ws().getDiseases() : {};
        if (current && Object.keys(current).length >= 4) return current;
        const loaded = await ws().fetchJson("/api/diseases");
        ws().setDiseases?.(loaded);
        return loaded;
    }

    /* ===== Menu & Welcome ===== */
    function showWelcome({announceReset = false} = {}) {
        state.mode = "idle";
        setModeBadge("Sẵn sàng");
        setInputHint("Chọn một gợi ý bên trên hoặc nhập trực tiếp (ví dụ: tiểu đường, đặt lịch, glucose OGTT là gì, mã LH-…).");
        const intro = announceReset
            ? "Đã bắt đầu cuộc thoại mới. Bạn muốn thực hiện thao tác nào?"
            : "Xin chào! Bạn muốn nhập chỉ số, đặt lịch chuyên gia mẫu hay tìm hiểu thêm về kết quả?";
        appendMessage("bot", [intro], {isInitial: !announceReset});
        setQuickReplies([
            {label: "Nhập chỉ số & Suy luận", action: "start_dx", primary: true},
            {label: "Đặt lịch chuyên gia mẫu", action: "start_booking"},
            {label: "Tra cứu mã hẹn (LH-…)", action: "start_lookup"},
            {label: "Hỏi kiến thức có nguồn", action: "show_knowledge_menu"},
        ]);
        updateContextSidebar();
    }

    /* ===== Luồng 1: Chỉ số & Suy luận ===== */
    async function startDiagnosisFlow() {
        const sid = state.sessionId;
        setBusy(true);
        try {
            const catalog = await ensureDiseasesLoaded();
            if (sid !== state.sessionId) return;
            state.mode = "dx_choose_disease";
            state.dx = {
                diseaseKey: null,
                fieldIndex: 0,
                values: {},
                editingFieldKey: null,
                returnToReview: false,
                lastTrace: state.dx.lastTrace,
                lastInputs: state.dx.lastInputs,
                lastDiseaseKey: state.dx.lastDiseaseKey,
            };
            setModeBadge("Luồng 1 · Chọn nhóm bệnh");
            setInputHint("Chọn một trong 4 nhóm bệnh (Tim mạch, Tiểu đường, Gan, Thận).");

            const list = make("ul", undefined, "assistant-bullet-list");
            for (const key of DISEASE_ORDER) {
                const d = catalog[key];
                if (!d) continue;
                const modeLabel = d.has_target_rules ? "ML + Hệ luật mờ" : "Chỉ chạy ML";
                list.append(make("li", d.name + " (" + d.dataset.toUpperCase() + " · " + modeLabel + ")"));
            }
            appendMessage("bot", [
                "Luồng 1 · Nhập chỉ số & Suy luận (dùng chung API với biểu mẫu trực tiếp). Bạn muốn kiểm tra nhóm bệnh nào?",
            ], {extraNode: list});

            setQuickReplies([
                ...DISEASE_ORDER.filter(k => catalog[k]).map(k => ({
                    label: catalog[k].name.replace(/^Bệnh /, "") + " (" + catalog[k].dataset.toUpperCase() + ")",
                    action: "dx_choose_disease",
                    value: k,
                    userText: catalog[k].name,
                })),
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } catch {
            if (sid !== state.sessionId) return;
            appendMessage("bot", [
                "Hiện chưa tải được danh sách nhóm bệnh từ máy chủ (/api/diseases). Vui lòng thử lại sau.",
            ], {urgent: true});
            setQuickReplies([
                {label: "Thử tải lại", action: "start_dx", primary: true},
                {label: "Menu chính", action: "home_menu"},
            ]);
        } finally {
            if (sid === state.sessionId) setBusy(false);
        }
    }

    function beginDiseaseCollection(diseaseKey) {
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const disease = catalog[diseaseKey];
        if (!disease) return;

        state.dx.diseaseKey = diseaseKey;
        state.dx.fieldIndex = 0;
        state.dx.values = {};
        state.dx.editingFieldKey = null;
        state.dx.returnToReview = false;
        state.mode = "dx_collect_field";

        const modeDesc = disease.has_target_rules
            ? "Kết hợp mô hình ML và hệ luật mờ."
            : "Nhóm này hiện chỉ chạy mô hình ML (chưa có luật đích).";
        const note = ws().DATASET_INPUT_NOTES?.[disease.dataset];
        const lines = [
            "Đã chọn " + disease.name + " (" + disease.dataset.toUpperCase() + "). " + modeDesc,
            "Tôi sẽ hỏi lần lượt " + disease.fields.length + ' chỉ số theo schema. Bạn có thể chọn "Chưa biết" cho bất kỳ chỉ số nào chưa có hoặc gõ "sửa <tên chỉ số>" để chỉnh lại.',
        ];
        if (note) lines.push("Lưu ý bộ dữ liệu: " + note);
        appendMessage("bot", lines);
        promptCurrentField();
    }

    function findNextUnfilledIndex(disease) {
        for (let i = 0; i < disease.fields.length; i++) {
            if (!Object.prototype.hasOwnProperty.call(state.dx.values, disease.fields[i].key)) {
                return i;
            }
        }
        return -1;
    }

    function promptCurrentField() {
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const disease = catalog[state.dx.diseaseKey];
        if (!disease) return;

        const nextIdx = findNextUnfilledIndex(disease);
        if (nextIdx === -1) {
            showDiagnosisReview();
            return;
        }
        state.dx.fieldIndex = nextIdx;
        state.mode = "dx_collect_field";

        const field = disease.fields[nextIdx];
        const label = ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label;
        const rangeText = formatRangeWithUnit(field, disease.dataset);
        const note = getFieldNote(field, disease.dataset);

        setModeBadge("Luồng 1 · Chỉ số " + (nextIdx + 1) + "/" + disease.fields.length);
        setInputHint("Nhập " + (field.key === "age" ? "số nguyên" : "số") + " từ " + rangeText + ', gõ "chưa biết" để để trống, hoặc "sửa <tên chỉ số>".');

        const promptLines = [
            "Chỉ số " + (nextIdx + 1) + "/" + disease.fields.length + ": " + label + " — miền hợp lệ: " + rangeText +
            (field.key === "age" ? " (số nguyên)." : "."),
        ];
        if (note) promptLines.push("Ghi chú phép đo: " + note);
        promptLines.push('Nhập giá trị số, bấm/gõ "Chưa biết" nếu chưa có trên phiếu khám, hoặc gõ "sửa <tên chỉ số>".');
        appendMessage("bot", promptLines);

        const chips = [
            {label: "Chưa biết (bỏ trống)", action: "dx_unknown", userText: "Chưa biết"},
        ];
        if (Object.keys(state.dx.values).length > 0) {
            chips.push({label: "Sửa chỉ số đã nhập", action: "dx_open_edit"});
        }
        chips.push(
            {label: "Đổi nhóm bệnh", action: "start_dx"},
            {label: "Menu chính", action: "home_menu"}
        );
        setQuickReplies(chips);
        updateContextSidebar();
    }

    function openEditFieldPicker() {
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const disease = catalog[state.dx.diseaseKey];
        if (!disease) return;

        const allFilled = findNextUnfilledIndex(disease) === -1;
        state.dx.returnToReview = allFilled;
        state.mode = "dx_choose_edit_field";
        setModeBadge("Luồng 1 · Chọn chỉ số cần sửa");
        setInputHint("Chọn tên chỉ số muốn sửa bên trên hoặc gõ tên chỉ số (ví dụ: glucose, bmi, tuổi, chol).");

        appendMessage("bot", ["Bạn muốn sửa chỉ số nào của " + disease.name + "?"]);
        const chips = disease.fields.map(field => {
            const label = ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label;
            const hasVal = Object.prototype.hasOwnProperty.call(state.dx.values, field.key);
            const cur = hasVal ? formatInputValue(field, state.dx.values[field.key], disease.dataset) : "chưa nhập";
            return {
                label: "Sửa " + label + " (" + cur + ")",
                action: "dx_pick_edit_field",
                value: field.key,
                userText: "Sửa " + label,
            };
        });
        if (allFilled) {
            chips.push({label: "Quay lại xem lại & chạy", action: "dx_back_review"});
        } else {
            chips.push({label: "Tiếp tục nhập chỉ số", action: "dx_resume_collect"});
        }
        setQuickReplies(chips);
        updateContextSidebar();
    }

    function promptEditField(fieldKey) {
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const disease = catalog[state.dx.diseaseKey];
        const field = disease?.fields?.find(f => f.key === fieldKey);
        if (!disease || !field) {
            openEditFieldPicker();
            return;
        }
        state.dx.returnToReview = findNextUnfilledIndex(disease) === -1;
        state.dx.editingFieldKey = field.key;
        state.mode = "dx_edit_field";

        const label = ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label;
        const rangeText = formatRangeWithUnit(field, disease.dataset);
        const hasVal = Object.prototype.hasOwnProperty.call(state.dx.values, field.key);
        const curText = hasVal ? formatInputValue(field, state.dx.values[field.key], disease.dataset) : "chưa nhập";
        const note = getFieldNote(field, disease.dataset);

        setModeBadge("Luồng 1 · Đang sửa " + label);
        setInputHint("Nhập giá trị mới cho " + label + " (" + rangeText + ') hoặc chọn "Chưa biết".');

        const lines = [
            "Đang sửa " + label + " (hiện tại: " + curText + "). Miền hợp lệ: " + rangeText + (field.key === "age" ? " (số nguyên)." : "."),
        ];
        if (note) lines.push("Ghi chú phép đo: " + note);
        lines.push('Nhập giá trị mới hoặc chọn "Chưa biết".');
        appendMessage("bot", lines);

        setQuickReplies([
            {label: "Chưa biết (bỏ trống)", action: "dx_unknown", userText: "Chưa biết"},
            {label: "Giữ nguyên giá trị cũ", action: state.dx.returnToReview ? "dx_back_review" : "dx_resume_collect"},
            {label: "Sửa chỉ số khác", action: "dx_open_edit"},
        ]);
        updateContextSidebar();
    }

    function showDiagnosisReview() {
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const disease = catalog[state.dx.diseaseKey];
        if (!disease) return;

        state.mode = "dx_review";
        state.dx.editingFieldKey = null;
        setModeBadge("Luồng 1 · Kiểm tra trước khi chạy");
        setInputHint('Bấm "Chạy suy luận", chọn "Sửa chỉ số" hoặc gõ "sửa <tên chỉ số>".');

        const card = make("div", undefined, "assistant-card assistant-draft-card");
        card.append(make("strong", "Tóm tắt chỉ số · " + disease.name + " (" + disease.dataset.toUpperCase() + ")", "assistant-card-title"));

        const dl = make("dl", undefined, "assistant-kv-list");
        const missingLabels = [];
        for (const field of disease.fields) {
            const label = ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label;
            const val = state.dx.values[field.key];
            if (val === null) missingLabels.push(label);
            const row = make("div");
            row.append(
                make("dt", label),
                make("dd", formatInputValue(field, val, disease.dataset), val === null ? "is-unknown" : "")
            );
            dl.append(row);
        }
        card.append(dl);

        if (missingLabels.length) {
            card.append(make(
                "p",
                "Chỉ số để Chưa biết (" + missingLabels.join(", ") + "): ML sẽ tự điền bằng trung vị học từ tập train, còn hệ luật giữ trạng thái Chưa biết.",
                "assistant-card-note"
            ));
        }

        appendMessage("bot", [
            "Đã đủ dữ kiện cho " + disease.name + ". Bạn kiểm tra lại bên dưới rồi bấm Chạy suy luận hoặc Sửa chỉ số nếu cần.",
        ], {extraNode: card});

        setQuickReplies([
            {label: "Chạy suy luận", action: "dx_submit", primary: true},
            {label: "Sửa chỉ số", action: "dx_open_edit"},
            {label: "Đổi nhóm bệnh", action: "start_dx"},
            {label: "Menu chính", action: "home_menu"},
        ]);
        updateContextSidebar();
    }

    function buildTraceSummaryCard(trace, disease, diseaseKey, sentInputs) {
        const scoreFmt = ws().scoreFormat || new Intl.NumberFormat("vi-VN", {style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1});
        const mathFmt = ws().mathFormat || new Intl.NumberFormat("vi-VN", {minimumFractionDigits: 3, maximumFractionDigits: 3});
        const factLabels = ws().factLabels || {};

        const result = trace.result;
        const targetRules = (trace.fired_rules || []).filter(r => r.used_in_fusion);
        const secondaryRules = (trace.fired_rules || []).filter(r => !r.used_in_fusion);
        const missingFields = disease.fields.filter(f => sentInputs[f.key] === null);

        const card = make("div", undefined, "assistant-card assistant-trace-card");
        const head = make("div", undefined, "assistant-card-head");
        head.append(
            make("span", disease.dataset.toUpperCase() + (disease.has_target_rules ? " · ML + Hệ luật mờ" : " · Chỉ ML"), "assistant-card-pill"),
            make("span", "Nhãn dự đoán: " + result.predicted_label + (result.predicted_label === 1 ? " (≥ 50%)" : " (< 50%)"), "assistant-card-verdict " + (result.predicted_label === 1 ? "is-pos" : "is-neg"))
        );
        card.append(head);

        const metrics = make("div", undefined, "assistant-score-grid");
        const mlBox = make("div", undefined, "assistant-score-cell");
        mlBox.append(make("small", "Điểm ML (" + trace.ml.model + ")"), make("strong", scoreFmt.format(trace.ml.score)));
        const ruleBox = make("div", undefined, "assistant-score-cell");
        ruleBox.append(
            make("small", "Điểm hệ luật"),
            make("strong", result.rule_score === null ? "Không khớp" : scoreFmt.format(result.rule_score))
        );
        const combBox = make("div", undefined, "assistant-score-cell is-combined");
        combBox.append(
            make("small", disease.has_target_rules ? "Điểm kết hợp" : "Điểm hỗ trợ (ML)"),
            make("strong", scoreFmt.format(result.combined_score))
        );
        metrics.append(mlBox, ruleBox, combBox);
        card.append(metrics);

        const explainList = make("ul", undefined, "assistant-explain-list");
        if (targetRules.length > 0) {
            for (const rule of targetRules) {
                const detail = (rule.base_cf != null && rule.degree != null && rule.degree < 1)
                    ? (" (CF gốc " + scoreFmt.format(rule.base_cf) + " × μ " + scoreFmt.format(rule.degree) + ")")
                    : "";
                explainList.append(make(
                    "li",
                    "Luật đích khớp [" + rule.id + "]: " + rule.conclusion + " — CF " + scoreFmt.format(rule.cf) + detail + "."
                ));
            }
            explainList.append(make(
                "li",
                "Công thức gộp: C_new = C_rule + p × (1 − C_rule) = " +
                mathFmt.format(result.rule_score) + " + " + mathFmt.format(trace.ml.score) +
                " × (1 − " + mathFmt.format(result.rule_score) + ") = " + mathFmt.format(result.combined_score) +
                " (" + scoreFmt.format(result.combined_score) + ")."
            ));
        } else {
            const reason = disease.has_target_rules
                ? "Trạng thái luật: no_matching_target_rule (không có luật đích nào khớp với dữ kiện hiện tại), nên điểm kết hợp giữ nguyên theo ML: C_new = p = " + scoreFmt.format(result.combined_score) + "."
                : "Trạng thái luật: no_matching_target_rule (nhóm bệnh này chỉ chạy mô hình ML, chưa có luật đích), nên điểm hỗ trợ bằng điểm ML: " + scoreFmt.format(result.combined_score) + ".";
            explainList.append(make("li", reason));
        }

        if (secondaryRules.length > 0) {
            explainList.append(make(
                "li",
                "Luật phụ tham khảo (không cộng vào điểm): " + secondaryRules.map(r => r.id + " (CF " + scoreFmt.format(r.cf) + ")").join(", ") + "."
            ));
        }

        const derivedFacts = (trace.facts || []).filter(f => f.key !== null);
        if (derivedFacts.length > 0) {
            const factParts = derivedFacts.map(f => {
                const name = factLabels[f.key] || f.key;
                if (f.value_boolean === null) return name + ": Chưa biết";
                if (f.membership !== null && f.membership > 0 && f.membership < 1) {
                    return name + ": mờ μ = " + scoreFmt.format(f.membership);
                }
                return name + ": " + (f.value_boolean ? "Đúng" : "Sai") + (f.membership !== null ? " (μ = " + scoreFmt.format(f.membership) + ")" : "");
            });
            explainList.append(make("li", "Dữ kiện dẫn xuất cho luật: " + factParts.join("; ") + "."));
        }

        if (missingFields.length > 0) {
            const missingNames = missingFields.map(f => ws().cleanFieldLabel ? ws().cleanFieldLabel(f) : f.label);
            explainList.append(make(
                "li",
                "Xử lý giá trị Chưa biết (" + missingNames.join(", ") + "): mô hình ML tự điền bằng trung vị học từ tập train để tính điểm; hệ luật giữ dữ kiện ở trạng thái Chưa biết và không suy đoán thay."
            ));
        }
        card.append(explainList);

        card.append(make(
            "p",
            "Lưu ý: Điểm phần trăm là điểm hỗ trợ lớp dương chưa hiệu chỉnh theo nhãn bộ dữ liệu nghiên cứu, không phải xác suất chẩn đoán lâm sàng.",
            "assistant-card-note"
        ));

        const actions = make("div", undefined, "assistant-card-actions");
        const openWsBtn = make("button", "Xem chi tiết đầy đủ trong Suy luận", "ghost-btn");
        openWsBtn.type = "button";
        openWsBtn.addEventListener("click", () => {
            ws().openDiagnosisInWorkspace?.(diseaseKey, sentInputs, trace);
        });
        actions.append(
            openWsBtn,
            makeAnchorLink("#knowledgeMeasurements", "Tên phép đo & đơn vị"),
            makeAnchorLink("#knowledgeInterpretation", "Cách đọc điểm & giới hạn")
        );
        card.append(actions);
        return card;
    }

    async function submitDiagnosisFromAssistant() {
        if (state.busy || state.mode !== "dx_review") return;
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const diseaseKey = state.dx.diseaseKey;
        const disease = catalog[diseaseKey];
        if (!disease) return;

        const orderedInputs = {};
        for (const field of disease.fields) {
            orderedInputs[field.key] = Object.prototype.hasOwnProperty.call(state.dx.values, field.key)
                ? state.dx.values[field.key]
                : null;
        }

        const sid = state.sessionId;
        setBusy(true, {writing: true});
        try {
            const data = await ws().fetchJson("/api/diagnose", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({disease: diseaseKey, inputs: orderedInputs}),
            });
            ws().loadHistory?.();
            if (sid !== state.sessionId) return;
            state.dx.lastTrace = data.trace;
            state.dx.lastInputs = orderedInputs;
            state.dx.lastDiseaseKey = diseaseKey;
            state.mode = "dx_done";
            setModeBadge("Luồng 1 · Đã có kết quả");
            setInputHint("Bạn có thể sửa chỉ số để chạy lại, đặt lịch chuyên gia mẫu hoặc hỏi thêm kiến thức có nguồn.");

            const traceCard = buildTraceSummaryCard(data.trace, disease, diseaseKey, orderedInputs);
            appendMessage("bot", [
                "Đã hoàn tất suy luận cho " + disease.name + " qua API dùng chung và cập nhật Lịch sử SQLite:",
            ], {extraNode: traceCard});

            setQuickReplies([
                {label: "Sửa chỉ số & chạy lại", action: "dx_open_edit"},
                {label: "Suy luận nhóm bệnh khác", action: "start_dx"},
                {label: "Đặt lịch chuyên gia mẫu", action: "start_booking", primary: true},
                {label: "Menu chính", action: "home_menu"},
            ]);
        } catch (error) {
            if (sid !== state.sessionId) return;
            if (error?.status === 400 && error.fields) {
                const errMsgs = Object.values(error.fields);
                appendMessage("bot", [
                    "Máy chủ báo dữ liệu chưa hợp lệ (400) và chưa ghi lịch sử: " + errMsgs.join(" "),
                    "Bạn vui lòng chọn chỉ số cần sửa bên dưới rồi chạy lại.",
                ], {urgent: true});
                state.mode = "dx_review";
                setQuickReplies([
                    {label: "Sửa chỉ số", action: "dx_open_edit", primary: true},
                    {label: "Đổi nhóm bệnh", action: "start_dx"},
                    {label: "Menu chính", action: "home_menu"},
                ]);
            } else if (error?.status === 503) {
                appendMessage("bot", [
                    error.fields?.model || "Mô hình ML chưa sẵn sàng (503). Vui lòng kiểm tra cấu hình mô hình.",
                ], {urgent: true});
                state.mode = "dx_review";
                setQuickReplies([
                    {label: "Thử chạy lại", action: "dx_submit", primary: true},
                    {label: "Menu chính", action: "home_menu"},
                ]);
            } else {
                appendMessage("bot", [
                    "Không kết nối được tới API suy luận. Bạn có thể thử chạy lại.",
                ], {urgent: true});
                state.mode = "dx_review";
                setQuickReplies([
                    {label: "Thử chạy lại", action: "dx_submit", primary: true},
                    {label: "Menu chính", action: "home_menu"},
                ]);
            }
        } finally {
            if (sid === state.sessionId) {
                setBusy(false);
                updateContextSidebar();
            }
        }
    }

    /* ===== Luồng 2: Tra cứu & Đặt lịch chuyên gia mẫu ===== */
    async function startBookingFlow() {
        const sid = state.sessionId;
        state.booking.experts = [];
        state.booking.selectedExpert = null;
        state.booking.slots = [];
        state.booking.pendingSlot = null;
        state.mode = "book_choose_expert";
        setBusy(true);
        try {
            const rows = await ws().fetchJson("/api/experts");
            if (sid !== state.sessionId) return;
            const experts = Array.isArray(rows) ? rows : [];
            state.booking.experts = experts;

            setModeBadge("Luồng 2 · Chọn chuyên gia mẫu");
            setInputHint("Chọn một chuyên gia bên trên hoặc nhập số thứ tự / tên chuyên gia / chuyên khoa.");

            if (!experts.length) {
                appendMessage("bot", ["Hiện chưa có chuyên gia mẫu nào trong cơ sở dữ liệu."]);
                setQuickReplies([{label: "Menu chính", action: "home_menu"}]);
                updateContextSidebar();
                return;
            }

            const list = make("ol", undefined, "assistant-bullet-list");
            for (const exp of experts) {
                list.append(make("li", exp.name + " — " + exp.specialty));
            }
            appendMessage("bot", [
                "Luồng 2 · Tra cứu & Đặt lịch chuyên gia mẫu (dữ liệu demo SQLite, giờ Việt Nam UTC+7, không thu thông tin cá nhân). Bạn muốn xem khung giờ trống của chuyên gia nào?",
            ], {extraNode: list});

            setQuickReplies([
                ...experts.map(exp => ({
                    label: exp.name + " · " + exp.specialty,
                    action: "book_pick_expert",
                    value: exp.id,
                    userText: exp.name,
                })),
                {label: "Tra cứu mã hẹn (LH-…)", action: "start_lookup"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } catch {
            if (sid !== state.sessionId) return;
            setModeBadge("Luồng 2 · Chưa tải được chuyên gia");
            setInputHint("Bấm Thử tải lại chuyên gia để tiếp tục.");
            appendMessage("bot", [
                "Chưa tải được danh sách chuyên gia mẫu từ máy chủ (/api/experts). Vui lòng thử lại.",
            ], {urgent: true});
            setQuickReplies([
                {label: "Thử tải lại chuyên gia", action: "start_booking", primary: true},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } finally {
            if (sid === state.sessionId) setBusy(false);
        }
    }

    async function loadSlotsForAssistant(expert, {afterConflict = false, conflictDetail = ""} = {}) {
        const sid = state.sessionId;
        state.booking.selectedExpert = expert;
        state.booking.slots = [];
        state.booking.pendingSlot = null;
        state.mode = "book_choose_expert";
        setBusy(true);
        try {
            const rows = await ws().fetchJson("/api/experts/" + encodeURIComponent(expert.id) + "/slots");
            if (sid !== state.sessionId) return;
            const slots = Array.isArray(rows) ? rows : [];
            state.booking.slots = slots;

            if (!slots.length) {
                state.mode = "book_choose_expert";
                setModeBadge("Luồng 2 · Chuyên gia hết giờ trống");
                setInputHint("Chuyên gia đã hết khung giờ trống — hãy chọn chuyên gia khác bên trên.");

                const intro = afterConflict
                    ? (conflictDetail + " Đã tải lại lịch trống: " + expert.name + " hiện không còn khung giờ trống nào nữa. Vui lòng chọn chuyên gia khác.")
                    : (expert.name + " (" + expert.specialty + ") hiện không còn khung giờ trống nào. Bạn có thể chọn chuyên gia khác bên dưới.");
                appendMessage("bot", [intro], {urgent: afterConflict});

                const otherExperts = state.booking.experts.filter(e => e.id !== expert.id);
                setQuickReplies([
                    ...otherExperts.map(exp => ({
                        label: exp.name + " · " + exp.specialty,
                        action: "book_pick_expert",
                        value: exp.id,
                        userText: exp.name,
                    })),
                    {label: "Làm mới danh sách chuyên gia", action: "start_booking"},
                    {label: "Menu chính", action: "home_menu"},
                ]);
                updateContextSidebar();
                return;
            }

            state.mode = "book_choose_slot";
            setModeBadge("Luồng 2 · Chọn khung giờ (UTC+7)");
            setInputHint("Chọn một khung giờ trống bên trên hoặc nhập số thứ tự (ví dụ: 1) / giờ (ví dụ: 08:30).");

            const list = make("ol", undefined, "assistant-bullet-list");
            for (const slot of slots) {
                const formatted = ws().formatVietnamSlotTime(slot.starts_at);
                list.append(make("li", formatted.fullLabel));
            }
            const headerMsg = afterConflict
                ? (conflictDetail + " Danh sách giờ trống mới nhất của " + expert.name + " còn " + slots.length + " khung giờ (giờ Việt Nam UTC+7). Hãy chọn khung giờ khác để xác nhận lại:")
                : (expert.name + " (" + expert.specialty + ") hiện có " + slots.length + " khung giờ trống theo giờ Việt Nam (UTC+7). Bạn chọn khung giờ nào?");
            appendMessage("bot", [headerMsg], {extraNode: list, urgent: afterConflict});

            setQuickReplies([
                ...slots.map(slot => {
                    const formatted = ws().formatVietnamSlotTime(slot.starts_at);
                    return {
                        label: formatted.timeLabel + " · " + formatted.dateLabel + " (UTC+7)",
                        action: "book_pick_slot",
                        value: slot.id,
                        userText: formatted.fullLabel,
                    };
                }),
                {label: "Chọn chuyên gia khác", action: "start_booking"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } catch {
            if (sid !== state.sessionId) return;
            setModeBadge("Luồng 2 · Chưa tải được giờ trống");
            setInputHint("Thử tải lại giờ trống hoặc chọn chuyên gia khác.");
            appendMessage("bot", [
                conflictDetail,
                "Chưa tải được khung giờ trống của " + expert.name + ". Bạn hãy thử lại hoặc chọn chuyên gia khác.",
            ], {urgent: true});
            setQuickReplies([
                {label: "Thử tải lại giờ trống", action: "book_pick_expert", value: expert.id, primary: true},
                {label: "Chọn chuyên gia khác", action: "start_booking"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } finally {
            if (sid === state.sessionId) setBusy(false);
        }
    }

    function showSlotConfirmation(slot) {
        const expert = state.booking.selectedExpert;
        if (!expert || !slot) return;

        state.booking.pendingSlot = slot;
        state.mode = "book_confirm";
        const formatted = ws().formatVietnamSlotTime(slot.starts_at);

        setModeBadge("Luồng 2 · Chờ xác nhận đặt lịch");
        setInputHint('Bấm/gõ "Xác nhận đặt lịch" để tạo mã hẹn, hoặc "Đổi ý / Hủy" để hủy mà không tạo lịch.');

        const card = make("div", undefined, "assistant-card assistant-booking-review");
        card.append(make("span", "Chờ xác nhận · Chưa tạo lịch hẹn", "booking-step-badge"));
        const dl = make("dl", undefined, "assistant-kv-list");
        const rows = [
            ["Chuyên gia", expert.name],
            ["Chuyên khoa", expert.specialty],
            ["Thời gian (UTC+7)", formatted.fullLabel],
            ["Mốc ISO 8601", formatted.iso],
        ];
        for (const [k, v] of rows) {
            const row = make("div");
            row.append(make("dt", k), make("dd", v));
            dl.append(row);
        }
        card.append(dl);
        card.append(make(
            "p",
            "Lịch hẹn chỉ được ghi vào SQLite sau khi bạn xác nhận tường minh. Nếu bạn đổi ý, sẽ không có lịch nào được tạo.",
            "assistant-card-note"
        ));

        appendMessage("bot", [
            "Nhắc lại thông tin trước khi đặt lịch mẫu: " + expert.name + " (" + expert.specialty + ") lúc " + formatted.fullLabel + ". Bạn có xác nhận đặt khung giờ này không?",
        ], {extraNode: card});

        setQuickReplies([
            {label: "Xác nhận đặt lịch", action: "book_confirm_yes", primary: true},
            {label: "Đổi ý / Hủy", action: "book_confirm_no", danger: true},
            {label: "Chọn khung giờ khác", action: "book_reselect_slot"},
            {label: "Chọn chuyên gia khác", action: "start_booking"},
        ]);
        updateContextSidebar();
    }

    function cancelBookingBeforeConfirm() {
        const expert = state.booking.selectedExpert;
        state.booking.pendingSlot = null;
        state.mode = "book_cancelled";
        setModeBadge("Luồng 2 · Đã hủy chưa tạo lịch");
        setInputHint("Chưa có lịch hẹn nào được tạo. Bạn có thể chọn giờ khác, đổi chuyên gia hoặc quay lại menu chính.");

        appendMessage("bot", [
            "Đã hủy thao tác đặt lịch theo yêu cầu của bạn — chưa có lịch hẹn nào được tạo trong cơ sở dữ liệu.",
            "Bạn muốn chọn khung giờ khác, chọn chuyên gia khác hay quay lại menu chính?",
        ]);

        const chips = [];
        if (expert) {
            chips.push({label: "Xem lại giờ trống của " + expert.name, action: "book_pick_expert", value: expert.id, userText: "Xem lại giờ trống của " + expert.name});
        }
        chips.push(
            {label: "Chọn chuyên gia khác", action: "start_booking"},
            {label: "Nhập chỉ số & Suy luận", action: "start_dx"},
            {label: "Menu chính", action: "home_menu"}
        );
        setQuickReplies(chips);
        updateContextSidebar();
    }

    function buildAssistantAppointmentCard(appointment, badgeText) {
        const codeId = "assistantBookingCode_" + (++state.codeSeq);
        const card = make("div", undefined, "booking-confirm-card assistant-appointment-card");

        const top = make("div", undefined, "booking-confirm-top");
        top.append(make("span", badgeText, "booking-confirmed-badge"));
        card.append(top);

        const codeRow = make("div", undefined, "booking-code-row");
        const codeGroup = make("div", undefined, "booking-code-group");
        codeGroup.append(make("span", "Mã hẹn", "booking-code-label"));
        const codeEl = make("code", appointment.code, "booking-code");
        codeEl.id = codeId;
        codeGroup.append(codeEl);

        const actions = make("div", undefined, "booking-code-actions");
        const copyWrap = make("span", undefined, "copy-wrap");
        const copyBtn = make("button", undefined, "copy-btn");
        copyBtn.type = "button";
        copyBtn.setAttribute("command", "--copy");
        copyBtn.setAttribute("commandfor", codeId);
        const iconCopy = make("span", "⧉", "icon-copy");
        const iconCheck = make("span", "✓", "icon-check");
        iconCopy.setAttribute("aria-hidden", "true");
        iconCheck.setAttribute("aria-hidden", "true");
        copyBtn.append(iconCopy, iconCheck, make("span", "Sao chép mã"), make("span", " " + appointment.code, "visually-hidden"));
        const copyTip = make("span", "", "copy-tip");
        copyTip.setAttribute("role", "status");
        copyWrap.append(copyBtn, copyTip);
        actions.append(copyWrap);

        const openExpertsBtn = make("button", "Xem trong Chuyên gia & lịch", "ghost-btn");
        openExpertsBtn.type = "button";
        openExpertsBtn.addEventListener("click", () => {
            ws().openAppointmentInExperts?.(appointment.code);
        });
        actions.append(openExpertsBtn);

        codeRow.append(codeGroup, actions);
        card.append(codeRow);

        const slotTime = ws().formatVietnamSlotTime(appointment.starts_at);
        const createdTime = ws().formatVietnamSlotTime(appointment.created_at);
        const dl = make("dl", undefined, "assistant-kv-list");
        const rows = [
            ["Chuyên gia", appointment.expert_name || ("#" + appointment.expert_id)],
            ["Chuyên khoa", appointment.specialty || "—"],
            ["Thời gian (UTC+7)", slotTime.fullLabel],
            ["Thời điểm xác nhận", createdTime.fullLabel],
        ];
        for (const [k, v] of rows) {
            const row = make("div");
            row.append(make("dt", k), make("dd", v));
            dl.append(row);
        }
        card.append(dl);
        return card;
    }

    async function confirmBookingFromAssistant() {
        if (state.busy || state.mode !== "book_confirm" || !state.booking.pendingSlot || !state.booking.selectedExpert) return;
        const targetSlot = state.booking.pendingSlot;
        const targetExpert = state.booking.selectedExpert;
        const formattedSlot = ws().formatVietnamSlotTime(targetSlot.starts_at);

        const sid = state.sessionId;
        let ownsBusy = true;
        setBusy(true, {writing: true});
        try {
            const appointment = await ws().fetchJson("/api/appointments", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({slot_id: targetSlot.id}),
            });
            state.booking.pendingSlot = null;
            state.booking.lastAppointment = appointment;
            state.booking.slots = state.booking.slots.filter(s => s.id !== targetSlot.id);
            state.mode = "book_done";

            setModeBadge("Luồng 2 · Đã xác nhận " + appointment.code);
            setInputHint("Bạn có thể tra cứu lại mã hẹn, đặt thêm lịch khác hoặc chạy suy luận chỉ số.");
            ws().showToast?.("Đã xác nhận lịch hẹn · Mã: " + appointment.code);

            const card = buildAssistantAppointmentCard(appointment, "Đã xác nhận lịch hẹn mẫu");
            appendMessage("bot", [
                "Đặt lịch mẫu thành công! Mã hẹn duy nhất của bạn là " + appointment.code +
                " (" + (appointment.expert_name || targetExpert.name) + " · " + formattedSlot.fullLabel + ").",
            ], {extraNode: card});

            setQuickReplies([
                {label: "Tra cứu lại mã " + appointment.code, action: "lookup_specific_code", value: appointment.code, userText: "Tra cứu mã " + appointment.code},
                {label: "Đặt thêm lịch khác", action: "start_booking"},
                {label: "Nhập chỉ số & Suy luận", action: "start_dx"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
            await ws().syncAfterBooking?.({expertId: targetExpert.id}).catch(() => {});
        } catch (error) {
            state.booking.pendingSlot = null;
            if (error?.status === 409 || error?.status === 404) {
                const detail = error.status === 409
                    ? "Khung giờ " + formattedSlot.fullLabel + " với " + targetExpert.name + " vừa có người khác đặt (409)."
                    : "Khung giờ đã chọn không còn tồn tại (404).";
                // The assistant's slot refresh now owns the busy state while both views reload.
                ownsBusy = false;
                await Promise.all([
                    loadSlotsForAssistant(targetExpert, {afterConflict: true, conflictDetail: detail}),
                    ws().syncAfterBooking?.({expertId: targetExpert.id}).catch(() => {}),
                ]);
                return;
            }
            const firstErr = error?.fields ? Object.values(error.fields)[0] : null;
            appendMessage("bot", [
                firstErr || "Chưa thể hoàn tất đặt lịch. Bạn có thể chọn lại khung giờ hoặc chuyên gia.",
            ], {urgent: true});
            state.mode = "book_choose_expert";
            setQuickReplies([
                {label: "Xem lại giờ trống của " + targetExpert.name, action: "book_pick_expert", value: targetExpert.id},
                {label: "Chọn chuyên gia khác", action: "start_booking"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } finally {
            if (ownsBusy && sid === state.sessionId) setBusy(false);
        }
    }

    /* ===== Tra cứu mã hẹn (GET /api/appointments/<code>) ===== */
    function startLookupFlow() {
        state.booking.pendingSlot = null;
        state.mode = "lookup_code";
        setModeBadge("Tra cứu mã hẹn");
        setInputHint("Nhập mã hẹn dạng LH-XXXXXXXX để tra cứu từ SQLite.");

        const lines = ["Vui lòng nhập mã hẹn đã được cấp (ví dụ: LH-7K9M2P4Q) để tra cứu thông tin xác nhận từ SQLite."];
        appendMessage("bot", lines);

        const chips = [];
        if (state.booking.lastAppointment?.code) {
            chips.push({
                label: "Tra mã vừa đặt (" + state.booking.lastAppointment.code + ")",
                action: "lookup_specific_code",
                value: state.booking.lastAppointment.code,
                userText: state.booking.lastAppointment.code,
                primary: true,
            });
        }
        chips.push(
            {label: "Đặt lịch chuyên gia mẫu", action: "start_booking"},
            {label: "Menu chính", action: "home_menu"}
        );
        setQuickReplies(chips);
        updateContextSidebar();
    }

    async function performCodeLookup(rawCode) {
        const code = String(rawCode || "").trim().toUpperCase();
        if (!code || code === "." || code === "..") {
            appendMessage("bot", [
                'Mã hẹn "' + code + '" không hợp lệ. Vui lòng nhập mã hẹn dạng LH-XXXXXXXX.',
            ], {urgent: true});
            return;
        }
        const sid = state.sessionId;
        state.booking.pendingSlot = null;
        setBusy(true);
        try {
            const appointment = await ws().fetchJson("/api/appointments/" + encodeURIComponent(code));
            if (sid !== state.sessionId) return;

            state.booking.lastAppointment = appointment;
            const card = buildAssistantAppointmentCard(appointment, "Đã tìm thấy lịch hẹn");
            appendMessage("bot", [
                "Đã tìm thấy lịch hẹn mã " + appointment.code + " trong cơ sở dữ liệu SQLite:",
            ], {extraNode: card});
            state.mode = "idle";
            setModeBadge("Tra cứu thành công · " + appointment.code);
            setInputHint("Bạn có thể tra mã khác, đặt thêm lịch hoặc chạy suy luận chỉ số.");
            setQuickReplies([
                {label: "Tra mã hẹn khác", action: "start_lookup"},
                {label: "Đặt lịch chuyên gia mẫu", action: "start_booking"},
                {label: "Nhập chỉ số & Suy luận", action: "start_dx"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } catch (error) {
            if (sid !== state.sessionId) return;
            if (error?.status === 404) {
                appendMessage("bot", [
                    error.fields?.code || ('Không tìm thấy lịch hẹn nào với mã "' + code + '". Vui lòng kiểm tra lại từng ký tự hoặc đặt lịch mới.'),
                ], {urgent: true});
            } else {
                appendMessage("bot", [
                    "Chưa kết nối được tới máy chủ tra cứu mã hẹn. Vui lòng thử lại.",
                ], {urgent: true});
            }
            state.mode = "lookup_code";
            setQuickReplies([
                {label: "Đặt lịch chuyên gia mẫu", action: "start_booking"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        } finally {
            if (sid === state.sessionId) setBusy(false);
        }
    }

    /* ===== Kiến thức có nguồn & Xử lý ngoài phạm vi ===== */
    function showKnowledgeMenu() {
        state.mode = "idle";
        setModeBadge("Kiến thức có nguồn");
        setInputHint("Chọn câu hỏi gợi ý bên trên hoặc gõ câu hỏi về phép đo, glucose OGTT, điểm hỗ trợ, giới hạn quần thể.");
        appendMessage("bot", [
            "Bạn muốn tìm hiểu nhanh nội dung nào? Mỗi câu trả lời đều tóm tắt ngắn và dẫn thẳng đến mục Kiến thức có nguồn gốc trên website.",
        ]);
        setQuickReplies([
            {label: "Glucose OGTT là gì?", action: "knowledge_topic", value: "ogtt", userText: "Glucose OGTT là gì?"},
            {label: "Điểm hỗ trợ nghĩa là gì?", action: "knowledge_topic", value: "support_score", userText: "Điểm hỗ trợ nghĩa là gì?"},
            {label: "Giới hạn quần thể Pima", action: "knowledge_topic", value: "population", userText: "Giới hạn quần thể Pima là gì?"},
            {label: "Chưa biết (null) hoạt động thế nào?", action: "knowledge_topic", value: "missing_null", userText: "Chưa biết (null) hoạt động thế nào?"},
            {label: "Tên phép đo trên phiếu khám", action: "knowledge_topic", value: "measurements", userText: "Cách nhận biết tên phép đo trên phiếu khám"},
            {label: "Menu chính", action: "home_menu"},
        ]);
        updateContextSidebar();
    }

    function answerKnowledgeTopic(topic, {preserveFlow = false} = {}) {
        const card = make("div", undefined, "assistant-card assistant-knowledge-card");
        let summary = "";
        let links = [];

        if (topic === "ogtt") {
            summary = "Trong bộ dữ liệu Pima (OpenML #37 / Smith et al., 1988), cột glucose (plas) là glucose huyết tương đo sau 2 giờ trong nghiệm pháp dung nạp glucose đường uống (OGTT) — không phải đường huyết lúc đói. Lưu ý: đơn vị cột nguồn chưa được xác minh trong tài liệu gốc nên hệ thống không gắn nhãn đơn vị cứng và không viết luật dựa trên đơn vị của cột này.";
            links = [
                {href: "#knowledgeMeasurements", label: "Mở mục 1 · Nhận biết tên phép đo (Pima OGTT)"},
                {href: "#knowledgeInterpretation", label: "Mở mục 2 · Giới hạn quần thể & điểm hỗ trợ"},
            ];
        } else if (topic === "measurements") {
            summary = "Bốn bộ dữ liệu dùng các phép đo khác nhau: Cleveland gồm tuổi, huyết áp lúc nghỉ trestbps (mmHg), cholesterol toàn phần (mg/dL); Pima gồm glucose 2 giờ OGTT (đơn vị nguồn chưa xác minh), BMI (kg/m²), tuổi; ILPD gồm bilirubin và albumin (đơn vị nguồn chưa xác minh, chỉ chạy ML); CKD gồm creatinine (mg/dL), huyết áp (mmHg, chưa rõ tâm thu hay tâm trương — chỉ chạy ML) và tuổi.";
            links = [
                {href: "#knowledgeMeasurements", label: "Mở mục 1 · Bảng nhận biết tên phép đo có nguồn"},
            ];
        } else if (topic === "support_score") {
            summary = "Điểm phần trăm hiển thị là điểm hỗ trợ lớp dương chưa hiệu chỉnh theo nhãn bộ dữ liệu nghiên cứu (không phải xác suất mắc bệnh lâm sàng). Nhãn dự đoán bằng 1 khi điểm kết hợp ≥ 50%. Hệ luật mờ liên tục tính CF = CF gốc × α (với α = min(μ_i) > 0) rồi gộp với ML đúng một lần theo C_new = C_rule + p × (1 − C_rule).";
            links = [
                {href: "#knowledgeInterpretation", label: "Mở mục 2 · Cách đọc điểm hỗ trợ & công thức mờ"},
            ];
        } else if (topic === "population") {
            summary = "Bộ dữ liệu Pima (OpenML #37) chỉ gồm 768 phụ nữ gốc Pima từ 21 tuổi trở lên sống gần Phoenix, Arizona (614 train / 154 holdout), nên không đại diện cho dân số chung hay nam giới. Các bộ còn lại cũng có cỡ mẫu nhỏ (Cleveland 303, CKD 400, ILPD 570), chỉ dùng cho mục đích học tập và đối chứng thuật toán.";
            links = [
                {href: "#knowledgeInterpretation", label: "Mở mục 2 · Giới hạn quần thể & dẫn nguồn gốc"},
            ];
        } else if (topic === "missing_null") {
            summary = 'Khi bạn chọn "Chưa biết" (gửi null), mô hình ML tự điền bằng trung vị học từ tập train để vẫn tính được điểm, còn hệ luật giữ dữ kiện đó ở trạng thái Chưa biết và không suy đoán thay (mọi luật đòi hỏi chỉ số thiếu sẽ không kích hoạt).';
            links = [
                {href: "#knowledgeInterpretation", label: "Mở mục 2 · Xử lý giá trị thiếu (null)"},
            ];
        } else {
            summary = "Mục Kiến thức gồm hai phần có dẫn 5 đường dẫn nguồn nghiên cứu gốc (UCI #45, OpenML #37, PMC2245318, UCI #225, UCI #336): (1) nhận biết tên phép đo & đơn vị chưa xác minh trên phiếu khám, và (2) cách đọc điểm hỗ trợ, xử lý null cùng giới hạn quần thể.";
            links = [
                {href: "#knowledgeMeasurements", label: "Mở mục 1 · Nhận biết tên phép đo"},
                {href: "#knowledgeInterpretation", label: "Mở mục 2 · Cách đọc điểm & giới hạn quần thể"},
            ];
        }

        card.append(make("p", summary));
        const linkWrap = make("div", undefined, "assistant-card-actions");
        for (const item of links) {
            linkWrap.append(makeAnchorLink(item.href, item.label));
        }
        card.append(linkWrap);
        appendMessage("bot", ["Tóm tắt từ tài liệu kiến thức có nguồn:"], {extraNode: card});

        if (!preserveFlow) {
            setModeBadge("Kiến thức có nguồn");
            setQuickReplies([
                {label: "Nhập chỉ số & Suy luận", action: "start_dx", primary: true},
                {label: "Đặt lịch chuyên gia mẫu", action: "start_booking"},
                {label: "Hỏi kiến thức khác", action: "show_knowledge_menu"},
                {label: "Menu chính", action: "home_menu"},
            ]);
            updateContextSidebar();
        }
    }

    function answerOutOfScopeClinical({preserveFlow = false} = {}) {
        const card = make("div", undefined, "assistant-card assistant-refusal-card");
        card.append(
            make("strong", "Ngoài phạm vi tư vấn của trợ lý học tập", "assistant-card-title"),
            make(
                "p",
                "Tôi không thể kê đơn thuốc, hướng dẫn liều dùng hay đưa ra chẩn đoán/phác đồ điều trị y khoa cá nhân. Nếu bạn cần trao đổi chuyên môn hoặc đang có triệu chứng bất thường, hãy trao đổi trực tiếp với bác sĩ hoặc đặt lịch trao đổi với chuyên gia."
            )
        );
        const actions = make("div", undefined, "assistant-card-actions");
        const bookBtn = make("button", "Đặt lịch trao đổi chuyên gia mẫu", "cta-primary");
        bookBtn.type = "button";
        bookBtn.addEventListener("click", () => {
            handleAction("start_booking", undefined, "Đặt lịch trao đổi chuyên gia mẫu");
        });
        actions.append(bookBtn, makeAnchorLink("#knowledgeInterpretation", "Đọc giới hạn sử dụng trong Kiến thức"));
        card.append(actions);

        appendMessage("bot", [
            "Câu hỏi của bạn thuộc phạm vi tư vấn y khoa lâm sàng ngoài nội dung đã duyệt của đồ án.",
        ], {extraNode: card});

        const chips = [
            {label: "Đặt lịch chuyên gia mẫu", action: "start_booking", primary: true},
        ];
        if (preserveFlow && state.mode.startsWith("dx_")) {
            chips.push({label: "Tiếp tục nhập chỉ số", action: "dx_resume_collect"});
        }
        chips.push(
            {label: "Hỏi kiến thức có nguồn", action: "show_knowledge_menu"},
            {label: "Menu chính", action: "home_menu"}
        );
        if (!preserveFlow) {
            state.mode = "idle";
            setModeBadge("Ngoài phạm vi tư vấn lâm sàng");
            setInputHint("Trợ lý không tư vấn kê đơn/chẩn đoán cá nhân — hãy đặt lịch chuyên gia mẫu hoặc hỏi kiến thức có nguồn.");
        }
        setQuickReplies(chips);
    }

    /* ===== Action Dispatcher ===== */
    async function handleAction(action, value, userLabel) {
        if (state.busy) return;
        if (userLabel) appendMessage("user", [userLabel]);

        if (action === "home_menu") {
            if (state.mode === "book_confirm") {
                cancelBookingBeforeConfirm();
                return;
            }
            showWelcome({announceReset: false});
            return;
        }
        if (action === "start_dx") {
            await startDiagnosisFlow();
            return;
        }
        if (action === "dx_choose_disease") {
            beginDiseaseCollection(value);
            return;
        }
        if (action === "dx_unknown") {
            await handleFieldValueInput("chưa biết", {fromButton: true});
            return;
        }
        if (action === "dx_open_edit") {
            openEditFieldPicker();
            return;
        }
        if (action === "dx_pick_edit_field") {
            promptEditField(value);
            return;
        }
        if (action === "dx_back_review") {
            showDiagnosisReview();
            return;
        }
        if (action === "dx_resume_collect") {
            promptCurrentField();
            return;
        }
        if (action === "dx_submit") {
            await submitDiagnosisFromAssistant();
            return;
        }
        if (action === "start_booking") {
            await startBookingFlow();
            return;
        }
        if (action === "book_pick_expert") {
            const expert = state.booking.experts.find(e => e.id === Number(value));
            if (expert) {
                await loadSlotsForAssistant(expert);
            } else {
                await startBookingFlow();
            }
            return;
        }
        if (action === "book_pick_slot") {
            const slot = state.booking.slots.find(s => s.id === Number(value));
            if (slot) {
                showSlotConfirmation(slot);
            } else if (state.booking.selectedExpert) {
                await loadSlotsForAssistant(state.booking.selectedExpert);
            }
            return;
        }
        if (action === "book_reselect_slot") {
            if (state.booking.selectedExpert) {
                await loadSlotsForAssistant(state.booking.selectedExpert);
            } else {
                await startBookingFlow();
            }
            return;
        }
        if (action === "book_confirm_yes") {
            await confirmBookingFromAssistant();
            return;
        }
        if (action === "book_confirm_no") {
            cancelBookingBeforeConfirm();
            return;
        }
        if (action === "start_lookup") {
            startLookupFlow();
            return;
        }
        if (action === "lookup_specific_code") {
            await performCodeLookup(value);
            return;
        }
        if (action === "show_knowledge_menu") {
            showKnowledgeMenu();
            return;
        }
        if (action === "knowledge_topic") {
            answerKnowledgeTopic(value);
            return;
        }
    }

    async function applyEditIntent(editIntent) {
        if (!editIntent) return false;
        if (!editIntent.field) {
            openEditFieldPicker();
            return true;
        }
        promptEditField(editIntent.field.key);
        if (editIntent.inlineValue) {
            await handleFieldValueInput(editIntent.inlineValue, {fromButton: true});
        }
        return true;
    }

    async function handleFieldValueInput(rawText, {fromButton = false} = {}) {
        const catalog = ws().getDiseases ? ws().getDiseases() : {};
        const disease = catalog[state.dx.diseaseKey];
        if (!disease) return;

        const isEdit = state.mode === "dx_edit_field";
        const field = isEdit
            ? disease.fields.find(f => f.key === state.dx.editingFieldKey)
            : disease.fields[state.dx.fieldIndex];
        if (!field) return;

        const norm = stripDiacritics(rawText);
        const label = ws().cleanFieldLabel ? ws().cleanFieldLabel(field) : field.label;

        if (!fromButton) {
            if (isEdit && /\b(?:giu nguyen|khong sua|ko sua|huy|quay lai|bo qua sua)\b|\bthoi\b(?!\s+gian)/.test(norm)) {
                state.dx.editingFieldKey = null;
                if (state.dx.returnToReview || findNextUnfilledIndex(disease) === -1) {
                    showDiagnosisReview();
                } else {
                    promptCurrentField();
                }
                return;
            }
            if (/\b(?:doi nhom benh|nhom benh khac|benh khac)\b/.test(norm)) {
                await startDiagnosisFlow();
                return;
            }
            if (/\b(?:dat lich|chuyen gia|lich hen|hen kham)\b/.test(norm)) {
                await startBookingFlow();
                return;
            }
            if (/\b(?:tra cuu|tra ma|ma hen)\b/.test(norm)) {
                startLookupFlow();
                return;
            }
            const editIntent = parseEditIntent(norm, disease);
            if (editIntent) {
                await applyEditIntent(editIntent);
                return;
            }
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: true});
                return;
            }
            if (norm !== "?" && looksLikeQuestion(rawText, norm)) {
                const topic = matchKnowledgeTopic(norm);
                if (topic) {
                    answerKnowledgeTopic(topic, {preserveFlow: true});
                    appendMessage("bot", [
                        "Tiếp tục nhập " + label + " (" + formatRangeWithUnit(field, disease.dataset) + ') hoặc chọn "Chưa biết".',
                    ]);
                    return;
                }
            }
        }

        if (isUnknownAnswer(norm)) {
            state.dx.values[field.key] = null;
            appendMessage("bot", [
                "Đã ghi nhận " + label + ": Chưa biết (gửi null — ML sẽ dùng trung vị tập train, hệ luật giữ trạng thái Chưa biết).",
            ]);
            if (isEdit) {
                state.dx.editingFieldKey = null;
                if (state.dx.returnToReview || findNextUnfilledIndex(disease) === -1) {
                    showDiagnosisReview();
                } else {
                    promptCurrentField();
                }
            } else {
                promptCurrentField();
            }
            return;
        }

        const parsed = parseAndValidateField(rawText, field, disease.dataset);
        if (!parsed.ok) {
            appendMessage("bot", [parsed.message], {urgent: true});
            return;
        }

        state.dx.values[field.key] = parsed.value;
        const formattedVal = formatInputValue(field, parsed.value, disease.dataset);
        appendMessage("bot", [
            (isEdit ? "Đã cập nhật " : "Đã ghi nhận ") + label + " = " + formattedVal + ".",
        ]);

        if (isEdit) {
            state.dx.editingFieldKey = null;
            if (state.dx.returnToReview || findNextUnfilledIndex(disease) === -1) {
                showDiagnosisReview();
            } else {
                promptCurrentField();
            }
        } else {
            promptCurrentField();
        }
    }

    function stripExpertTitles(norm) {
        return String(norm || "")
            .replace(/[^a-z0-9\s]/g, " ")
            .replace(/\b(?:pgs|gs|ts|ths|bs|bac si|chuyen gia|tien si|thac si|chuyen khoa|khoa)\b/g, " ")
            .replace(/\s+/g, " ")
            .trim();
    }

    function matchExpertFromText(rawText, norm, experts) {
        const numMatch = norm.match(/^(?:chuyen gia|bac si|bs|so)?\s*(\d+)$/);
        if (numMatch) {
            const n = Number(numMatch[1]);
            const byId = experts.find(e => e.id === n);
            if (byId) return byId;
            if (n >= 1 && n <= experts.length) return experts[n - 1];
        }

        const queryClean = stripExpertTitles(norm);
        if (queryClean.length < 2) return null;
        const queryTokens = queryClean.split(" ").filter(w => w.length >= 2);
        if (!queryTokens.length) return null;

        const diseaseHint = matchDiseaseKey(rawText, norm, {allowOrdinal: false});
        const diseaseSpecKeys = {
            heart: "tim mach",
            diabetes: "tieu duong",
            liver: "gan",
            kidney: "than",
        };

        let best = null;
        let bestScore = 0;
        let tied = false;

        for (const exp of experts) {
            const nameClean = stripExpertTitles(stripDiacritics(exp.name));
            const specClean = stripExpertTitles(stripDiacritics(exp.specialty));
            const nameTokens = nameClean.split(" ").filter(w => w.length >= 2);
            let score = 0;

            if (queryClean === nameClean || (nameClean.length >= 4 && hasWordPhrase(queryClean, nameClean))) {
                score += 120;
            }
            if (queryClean === specClean || (specClean.length >= 4 && hasWordPhrase(queryClean, specClean))) {
                score += 100;
            }

            let matchedNameTokens = 0;
            for (const tok of nameTokens) {
                if (queryTokens.includes(tok)) matchedNameTokens++;
            }
            if (matchedNameTokens > 0) {
                score += matchedNameTokens * 40;
                if (queryTokens.every(tok => nameTokens.includes(tok))) score += 30;
                const givenName = nameTokens[nameTokens.length - 1];
                if (givenName && queryTokens.includes(givenName)) score += 15;
            }

            const specSegments = String(exp.specialty || "").split(/[–—·\-/,]/);
            for (const seg of specSegments) {
                const segClean = stripExpertTitles(stripDiacritics(seg));
                if (segClean.length < 3) continue;
                if (
                    queryClean === segClean ||
                    hasWordPhrase(queryClean, segClean) ||
                    (queryClean.length >= 4 && hasWordPhrase(segClean, queryClean))
                ) {
                    score += 70;
                    break;
                }
            }

            if (diseaseHint && diseaseSpecKeys[diseaseHint] && hasWordPhrase(specClean, diseaseSpecKeys[diseaseHint])) {
                score += 65;
            }

            if (score > bestScore) {
                bestScore = score;
                best = exp;
                tied = false;
            } else if (score > 0 && score === bestScore) {
                tied = true;
            }
        }

        return (!tied && bestScore >= 40) ? best : null;
    }

    function matchSlotFromText(raw, norm, slots) {
        const numMatch = norm.match(/^(?:gio|khung gio|so)?\s*(\d+)$/);
        if (numMatch) {
            const idx = Number(numMatch[1]) - 1;
            if (idx >= 0 && idx < slots.length) return slots[idx];
            return null;
        }

        let targetTime = null;
        const colonTime = raw.match(/\b(\d{1,2}):(\d{2})\b/);
        const hTime = norm.match(/\b(\d{1,2})\s*h(?:\s*(\d{2}))?\b/);
        if (colonTime) {
            targetTime = colonTime[1].padStart(2, "0") + ":" + colonTime[2];
        } else if (hTime) {
            targetTime = hTime[1].padStart(2, "0") + ":" + (hTime[2] || "00");
        }

        let targetDate = null;
        const dateMatch = raw.match(/\b(\d{1,2})[\/\-](\d{1,2})(?:[\/\-](\d{2,4}))?\b/);
        if (dateMatch) {
            targetDate = dateMatch[1].padStart(2, "0") + "/" + dateMatch[2].padStart(2, "0");
        }

        if (targetTime && targetDate) {
            return slots.find(s => {
                const fmt = ws().formatVietnamSlotTime(s.starts_at);
                return fmt.timeLabel === targetTime && fmt.dateLabel.includes(targetDate);
            }) || null;
        }
        if (targetTime) {
            return slots.find(s => ws().formatVietnamSlotTime(s.starts_at).timeLabel === targetTime) || null;
        }
        if (targetDate) {
            const dateHits = slots.filter(s => ws().formatVietnamSlotTime(s.starts_at).dateLabel.includes(targetDate));
            return dateHits.length === 1 ? dateHits[0] : null;
        }

        if (norm.length >= 6 && !/^(?:utc|utc\+7|\d{4}|gio viet nam)$/.test(norm)) {
            const fullHits = slots.filter(s => {
                const full = stripDiacritics(ws().formatVietnamSlotTime(s.starts_at).fullLabel);
                return full.includes(norm);
            });
            if (fullHits.length === 1) return fullHits[0];
        }
        return null;
    }

    async function handleUserText(rawInput) {
        if (state.busy) return;
        const text = String(rawInput || "").trim();
        if (!text) return;

        appendMessage("user", [text]);
        const norm = stripDiacritics(text);

        // 1. Escape / menu reset in any state
        if (isResetCommand(norm)) {
            if (state.mode === "book_confirm") {
                cancelBookingBeforeConfirm();
            } else {
                showWelcome({announceReset: false});
            }
            return;
        }

        // 2. Direct booking code lookup (e.g., LH-7K9M2P4Q) from any state
        const codeMatch = text.match(BOOKING_CODE_RE);
        if (codeMatch) {
            await performCodeLookup(codeMatch[1]);
            return;
        }

        // 3. State-specific handling
        if (state.mode === "dx_choose_disease") {
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: false});
                return;
            }
            if (/\b(?:dat lich|chuyen gia|lich hen|hen kham)\b/.test(norm)) {
                await startBookingFlow();
                return;
            }
            if (/\b(?:tra cuu|tra ma|ma hen)\b/.test(norm)) {
                startLookupFlow();
                return;
            }
            if (looksLikeQuestion(text, norm)) {
                const topic = matchKnowledgeTopic(norm);
                if (topic) {
                    answerKnowledgeTopic(topic, {preserveFlow: true});
                    return;
                }
            }
            const dKey = matchDiseaseKey(text, norm, {allowOrdinal: true});
            if (dKey) {
                beginDiseaseCollection(dKey);
                return;
            }
            appendMessage("bot", [
                "Chưa nhận diện được nhóm bệnh. Vui lòng chọn hoặc gõ một trong 4 nhóm: Tim mạch, Tiểu đường, Gan hoặc Thận.",
            ], {urgent: true});
            return;
        }

        if (state.mode === "dx_collect_field" || state.mode === "dx_edit_field") {
            await handleFieldValueInput(text, {fromButton: false});
            return;
        }

        if (state.mode === "dx_choose_edit_field") {
            const catalog = ws().getDiseases ? ws().getDiseases() : {};
            const disease = catalog[state.dx.diseaseKey];
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: true});
                return;
            }
            if (/\b(?:doi nhom benh|nhom benh khac|benh khac)\b/.test(norm)) {
                await startDiagnosisFlow();
                return;
            }
            if (/\b(?:dat lich|chuyen gia|lich hen|hen kham)\b/.test(norm)) {
                await startBookingFlow();
                return;
            }
            const field = matchFieldInDisease(norm, disease);
            if (field) {
                const inlineVal = extractInlineEditValue(norm, field, disease);
                await applyEditIntent({field, inlineValue: inlineVal});
                return;
            }
            if (/\b(?:quay lai|xem lai|chay|tiep tuc|huy|giu nguyen)\b|\bthoi\b(?!\s+gian)/.test(norm)) {
                if (state.dx.returnToReview || findNextUnfilledIndex(disease) === -1) {
                    showDiagnosisReview();
                } else {
                    promptCurrentField();
                }
                return;
            }
            appendMessage("bot", [
                "Chưa rõ chỉ số cần sửa. Bạn hãy chọn một nút bên dưới hoặc gõ tên chỉ số (ví dụ: " +
                (disease?.fields || []).map(f => f.key).join(", ") + ").",
            ], {urgent: true});
            return;
        }

        if (state.mode === "dx_review") {
            const catalog = ws().getDiseases ? ws().getDiseases() : {};
            const disease = catalog[state.dx.diseaseKey];
            const editIntent = parseEditIntent(norm, disease);
            if (editIntent) {
                await applyEditIntent(editIntent);
                return;
            }
            if (/^(?:chay|chay suy luan|xac nhan|dong y|ok|gui|tiep tuc|suy luan)$/.test(norm)) {
                await submitDiagnosisFromAssistant();
                return;
            }
            if (/\b(?:doi nhom benh|nhom benh khac|benh khac)\b/.test(norm)) {
                await startDiagnosisFlow();
                return;
            }
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: false});
                return;
            }
            if (/\b(?:dat lich|chuyen gia|lich hen|hen kham)\b/.test(norm)) {
                await startBookingFlow();
                return;
            }
            if (/\b(?:tra cuu|tra ma|ma hen)\b/.test(norm)) {
                startLookupFlow();
                return;
            }
            if (looksLikeQuestion(text, norm)) {
                const topic = matchKnowledgeTopic(norm);
                if (topic) {
                    answerKnowledgeTopic(topic, {preserveFlow: true});
                    return;
                }
            }
            if (/\b(?:doi y|huy|khong chay|ko chay)\b|\bthoi\b(?!\s+gian)/.test(norm)) {
                appendMessage("bot", [
                    "Chưa chạy suy luận và chưa ghi lịch sử. Bạn có thể bấm Sửa chỉ số, Đổi nhóm bệnh hoặc quay lại Menu chính.",
                ]);
                return;
            }
            appendMessage("bot", [
                'Bạn có thể bấm/gõ "Chạy suy luận" để lấy kết quả, hoặc gõ "sửa <tên chỉ số>" để chỉnh lại giá trị trước khi chạy.',
            ]);
            return;
        }

        if (state.mode === "book_choose_expert") {
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: false});
                return;
            }
            if (/\b(?:tra cuu|tra ma|ma hen)\b/.test(norm)) {
                startLookupFlow();
                return;
            }
            if (/\b(?:nhap chi so|suy luan)\b/.test(norm)) {
                await startDiagnosisFlow();
                return;
            }
            if (looksLikeQuestion(text, norm)) {
                const topic = matchKnowledgeTopic(norm);
                if (topic) {
                    answerKnowledgeTopic(topic, {preserveFlow: true});
                    return;
                }
            }
            const expert = matchExpertFromText(text, norm, state.booking.experts);
            if (expert) {
                await loadSlotsForAssistant(expert);
                return;
            }
            appendMessage("bot", [
                "Chưa tìm thấy chuyên gia khớp với nội dung vừa nhập. Vui lòng chọn một chuyên gia trong danh sách bên dưới hoặc gõ số thứ tự (1–" + state.booking.experts.length + ").",
            ], {urgent: true});
            return;
        }

        if (state.mode === "book_choose_slot") {
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: false});
                return;
            }
            if (/\b(?:chuyen gia khac|doi chuyen gia|doi bac si)\b/.test(norm)) {
                await startBookingFlow();
                return;
            }
            if (/\b(?:tra cuu|tra ma|ma hen)\b/.test(norm)) {
                startLookupFlow();
                return;
            }
            if (/\b(?:nhap chi so|suy luan)\b/.test(norm)) {
                await startDiagnosisFlow();
                return;
            }
            if (/\b(?:tai lai|lam moi)\b/.test(norm) && state.booking.selectedExpert) {
                await loadSlotsForAssistant(state.booking.selectedExpert);
                return;
            }
            const slot = matchSlotFromText(text, norm, state.booking.slots);
            if (slot) {
                showSlotConfirmation(slot);
                return;
            }
            appendMessage("bot", [
                "Chưa nhận diện được khung giờ. Hãy bấm một nút khung giờ bên dưới hoặc nhập số thứ tự (1–" + state.booking.slots.length + ") hoặc giờ (ví dụ: 08:30).",
            ], {urgent: true});
            return;
        }

        if (state.mode === "book_confirm") {
            if (isOutOfScopeClinicalQuestion(norm)) {
                state.booking.pendingSlot = null;
                answerOutOfScopeClinical({preserveFlow: false});
                return;
            }
            const topic = looksLikeQuestion(text, norm) && matchKnowledgeTopic(norm);
            if (topic) {
                answerKnowledgeTopic(topic, {preserveFlow: true});
                return;
            }
            if (/\b(?:chuyen gia khac|doi chuyen gia|doi bac si)\b/.test(norm)) {
                state.booking.pendingSlot = null;
                await startBookingFlow();
                return;
            }
            if (/\b(?:doi gio|gio khac|khung gio khac)\b/.test(norm)) {
                state.booking.pendingSlot = null;
                if (state.booking.selectedExpert) {
                    await loadSlotsForAssistant(state.booking.selectedExpert);
                }
                return;
            }
            if (/\b(?:doi y|huy|khong|ko|k|dung|chua|khoan|bo|ngung|cancel|no|stop)\b|\bthoi\b(?!\s+gian)/.test(norm)) {
                cancelBookingBeforeConfirm();
                return;
            }
            if (/^(?:xac nhan(?: dat lich)?|dong y(?: dat lich)?)[.!]*$/.test(norm)) {
                await confirmBookingFromAssistant();
                return;
            }
            appendMessage("bot", [
                'Vui lòng xác nhận rõ bằng cách bấm/gõ "Xác nhận đặt lịch" để tạo mã hẹn, hoặc "Đổi ý / Hủy" để hủy mà không tạo lịch.',
            ]);
            return;
        }

        if (state.mode === "lookup_code") {
            if (isOutOfScopeClinicalQuestion(norm)) {
                answerOutOfScopeClinical({preserveFlow: false});
                return;
            }
            if (/\b(?:dat lich|chuyen gia|lich hen)\b/.test(norm)) {
                await startBookingFlow();
                return;
            }
            if (/\b(?:nhap chi so|suy luan)\b/.test(norm)) {
                await startDiagnosisFlow();
                return;
            }
            await performCodeLookup(text);
            return;
        }

        // 4. General routing for idle / dx_done / book_done / book_cancelled
        if (state.mode === "dx_done") {
            const catalog = ws().getDiseases ? ws().getDiseases() : {};
            const editIntent = parseEditIntent(norm, catalog[state.dx.diseaseKey]);
            if (editIntent) {
                await applyEditIntent(editIntent);
                return;
            }
        }

        if (isOutOfScopeClinicalQuestion(norm)) {
            answerOutOfScopeClinical({preserveFlow: false});
            return;
        }

        if (/\b(?:tra cuu|tra ma|ma hen|kiem tra lich)\b/.test(norm)) {
            startLookupFlow();
            return;
        }

        if (/\b(?:dat lich|chuyen gia|lich hen|hen kham|bac si)\b/.test(norm)) {
            await startBookingFlow();
            return;
        }

        const knowledgeTopic = matchKnowledgeTopic(norm);
        const directDisease = matchDiseaseKey(text, norm, {allowOrdinal: false});
        if (knowledgeTopic && (looksLikeQuestion(text, norm) || !directDisease)) {
            answerKnowledgeTopic(knowledgeTopic);
            return;
        }

        if (directDisease && !looksLikeQuestion(text, norm)) {
            const sid = state.sessionId;
            setBusy(true);
            try {
                await ensureDiseasesLoaded();
            } catch {
                if (sid === state.sessionId) setBusy(false);
                appendMessage("bot", ["Chưa tải được schema bệnh từ máy chủ."], {urgent: true});
                return;
            }
            if (sid !== state.sessionId) return;
            setBusy(false);
            beginDiseaseCollection(directDisease);
            return;
        }

        if (/\b(?:suy luan|nhap chi so|chi so|kiem tra|tinh diem|chay mau)\b/.test(norm)) {
            await startDiagnosisFlow();
            return;
        }

        if (/\btu van\b/.test(norm)) {
            await startBookingFlow();
            return;
        }

        if (knowledgeTopic) {
            answerKnowledgeTopic(knowledgeTopic);
            return;
        }

        // Fallback: gently guide back to supported offline flows
        appendMessage("bot", [
            "Tôi là trợ lý có hướng dẫn theo kịch bản cố định (không phải chatbot y khoa tự do). Bạn có thể chọn một trong các lối vào bên dưới: nhập chỉ số suy luận, đặt lịch chuyên gia mẫu, tra mã hẹn, hoặc hỏi kiến thức có nguồn.",
        ]);
        setQuickReplies([
            {label: "Nhập chỉ số & Suy luận", action: "start_dx", primary: true},
            {label: "Đặt lịch chuyên gia mẫu", action: "start_booking"},
            {label: "Tra cứu mã hẹn (LH-…)", action: "start_lookup"},
            {label: "Hỏi kiến thức có nguồn", action: "show_knowledge_menu"},
        ]);
    }

    function resetConversation() {
        if (state.writing) return;
        state.sessionId++;
        setBusy(false);
        state.dx = {
            diseaseKey: null,
            fieldIndex: 0,
            values: {},
            editingFieldKey: null,
            returnToReview: false,
            lastTrace: null,
            lastInputs: null,
            lastDiseaseKey: null,
        };
        state.booking = {
            experts: state.booking.experts,
            selectedExpert: null,
            slots: [],
            pendingSlot: null,
            lastAppointment: null,
        };
        byId("assistantMessages")?.replaceChildren();
        const input = byId("assistantInput");
        if (input) input.value = "";
        showWelcome({announceReset: true});
        input?.focus?.();
    }

    function init() {
        if (state.initialized) return;
        const container = byId("assistantMessages");
        if (!container) return;
        state.initialized = true;

        byId("assistantForm")?.addEventListener("submit", event => {
            event.preventDefault();
            const input = byId("assistantInput");
            const val = input?.value || "";
            if (!val.trim() || state.busy) return;
            if (input) input.value = "";
            handleUserText(val);
        });

        byId("assistantResetBtn")?.addEventListener("click", () => {
            resetConversation();
        });

        byId("assistantStartDxBtn")?.addEventListener("click", () => {
            handleAction("start_dx", undefined, "Nhập chỉ số & Suy luận");
        });
        byId("assistantStartBookBtn")?.addEventListener("click", () => {
            handleAction("start_booking", undefined, "Đặt lịch chuyên gia mẫu");
        });
        byId("assistantStartLookupBtn")?.addEventListener("click", () => {
            handleAction("start_lookup", undefined, "Tra cứu mã hẹn");
        });

        for (const link of document.querySelectorAll?.("[data-assistant-anchor]") || []) {
            link.addEventListener("click", event => {
                event.preventDefault();
                ws().navigateToHash?.(link.dataset.assistantAnchor || link.getAttribute("href"), {focusHeading: true});
            });
        }

        showWelcome({announceReset: false});
    }

    function onViewActivated() {
        if (!state.initialized) init();
        scrollTranscriptToBottom();
    }

    const MedicalAssistant = {
        init,
        onViewActivated,
        reset: resetConversation,
        submitText: text => handleUserText(text),
        triggerAction: (action, value, label) => handleAction(action, value, label),
        getState: () => ({
            initialized: state.initialized,
            mode: state.mode,
            busy: state.busy,
            dx: {
                diseaseKey: state.dx.diseaseKey,
                fieldIndex: state.dx.fieldIndex,
                values: {...state.dx.values},
                editingFieldKey: state.dx.editingFieldKey,
                lastTrace: state.dx.lastTrace,
                lastInputs: state.dx.lastInputs ? {...state.dx.lastInputs} : null,
                lastDiseaseKey: state.dx.lastDiseaseKey,
            },
            booking: {
                expertsCount: state.booking.experts.length,
                selectedExpert: state.booking.selectedExpert ? {...state.booking.selectedExpert} : null,
                slots: state.booking.slots.map(s => ({...s})),
                pendingSlot: state.booking.pendingSlot ? {...state.booking.pendingSlot} : null,
                lastAppointment: state.booking.lastAppointment ? {...state.booking.lastAppointment} : null,
            },
        }),
    };

    globalThis.MedicalAssistant = MedicalAssistant;
    if (typeof window !== "undefined") {
        window.MedicalAssistant = MedicalAssistant;
    }
})();
