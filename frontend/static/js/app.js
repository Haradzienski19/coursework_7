/* Клиент витрины «ЛитТренд»: Alpine-компонент поверх REST API. */

const STREAM_LABELS = {
    new_wave: "Новая волна",
    second_wave: "Вторая волна",
    rising_early: "Ранний сигнал",
    now: "Сейчас",
};

const FLAG_LABELS = {
    world_leads_ru: "мир опережает RU",
    reprint_risk: "риск переиздания",
    nobel_case: "нобелевский кейс",
    early_signal: "ранний сигнал",
    ru_signal: "RU-сигнал",
};

const STREAM_BADGE = {
    new_wave: "badge badge-teal",
    second_wave: "badge badge-indigo",
    rising_early: "badge badge-amber",
    now: "badge badge-slate",
};

const STREAM_ACCENT = {
    new_wave: "border-l-teal-400",
    second_wave: "border-l-indigo-400",
    rising_early: "border-l-amber-400",
    now: "border-l-slate-500",
};

function litTrendApp() {
    return {
        tabs: [
            { id: "now", label: "Тренды сейчас" },
            { id: "rising", label: "Вскоре взлетит" },
            { id: "clusters", label: "Кластеры" },
            { id: "directions", label: "Направления" },
            { id: "nobel", label: "Нобель" },
            { id: "search", label: "Поиск" },
            { id: "models", label: "ML-модели" },
            { id: "how", label: "Как это работает" },
        ],
        contourOptions: [
            { id: "all", label: "Все" },
            { id: "ru", label: "RU" },
            { id: "world", label: "Мир" },
        ],
        activeTab: "now",
        contour: "all",
        meta: null,
        error: null,
        loading: {
            now: false,
            rising: false,
            clusters: false,
            directions: false,
            nobel: false,
            models: false,
        },
        now: { items: [], as_of: null, run_id: null },
        rising: { items: [] },
        clusters: { items: [], clusters: [], run_id: null, as_of: null, count: 0 },
        clustersLoaded: false,
        directions: { items: [] },
        directionsLoaded: false,
        directionDetail: null,
        rollup: { items: [], levels: [] },
        slice: { contour: "RU", items: [] },
        nobel: { items: [], official_reference: "", note: "" },
        nobelIncludeIncomplete: false,
        search: { query: "", items: [], done: false, includeService: false },
        live: { title: "", author: "", loading: false, result: null, error: null },
        models: null,
        explain: { open: false, loading: false, data: null, error: null },
        series: { open: false, loading: false, title: "", data: null, error: null },
        updatedAt: { now: null, rising: null, clusters: null, directions: null, nobel: null },
        trendSort: "relevance",
        trendGroup: "relevance",
        trendGroups: [],
        _charts: {},

        async init() {
            Chart.defaults.color = "#94a3b8";
            Chart.defaults.borderColor = "rgba(51, 65, 85, 0.5)";
            await this.loadMeta();
            await this.loadNow();
            await this.loadRising();
        },

        async api(url, options) {
            const response = await fetch(url, options);
            if (!response.ok) {
                let detail = response.statusText;
                try {
                    const body = await response.json();
                    detail = body.detail || detail;
                } catch (error) {
                    // тело не является JSON — оставляем статус
                }
                throw new Error(detail);
            }
            return await response.json();
        },

        contourQuery() {
            return "&contour=" + this.contour;
        },

        async loadMeta() {
            try {
                this.meta = await this.api("/api/meta");
            } catch (error) {
                this.error = "Снимок недоступен: " + error.message;
            }
        },

        async loadNow() {
            this.loading.now = true;
            try {
                this.now = await this.api(
                    "/api/trends/now?limit=100&sort=" + this.trendSort +
                    "&group=" + this.trendGroup + this.contourQuery()
                );
                this.trendGroups = this.now.groups || [];
                this.updatedAt.now = new Date();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.loading.now = false;
            }
        },

        async loadRising() {
            this.loading.rising = true;
            try {
                this.rising = await this.api("/api/trends/rising?limit=100" + this.contourQuery());
                this.updatedAt.rising = new Date();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.loading.rising = false;
            }
        },

        async loadClusters() {
            this.loading.clusters = true;
            try {
                this.clusters = await this.api("/api/clusters?limit=20" + this.contourQuery());
                this.clustersLoaded = true;
                this.updatedAt.clusters = new Date();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.loading.clusters = false;
            }
        },

        async loadDirections() {
            this.loading.directions = true;
            try {
                this.directions = await this.api("/api/directions?limit=50" + this.contourQuery());
                this.rollup = await this.api("/api/olap/rollup");
                await this.loadSlice();
                this.directionsLoaded = true;
                this.updatedAt.directions = new Date();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.loading.directions = false;
            }
        },

        async loadSlice() {
            this.slice = await this.api("/api/olap/slice?contour=" + this.slice.contour + "&limit=30");
        },

        async setSliceContour(contour) {
            this.slice.contour = contour;
            await this.loadSlice();
        },

        async setContour(contour) {
            if (this.contour === contour) return;
            this.contour = contour;
            this.directionDetail = null;
            await Promise.all([this.loadNow(), this.loadRising()]);
            if (this.directionsLoaded) await this.loadDirections();
            if (this.clustersLoaded) await this.loadClusters();
        },

        async setTrendSort(sort) {
            if (this.trendSort === sort) return;
            this.trendSort = sort;
            await this.loadNow();
        },

        async setTrendGroup(group) {
            if (this.trendGroup === group) return;
            this.trendGroup = group;
            await this.loadNow();
        },

        async openDirection(directionId) {
            try {
                this.directionDetail = await this.api("/api/directions/" + directionId);
            } catch (error) {
                this.error = error.message;
                return;
            }
            await this.$nextTick();
            this.renderDirectionChart();
        },

        async loadNobel() {
            this.loading.nobel = true;
            try {
                const include = this.nobelIncludeIncomplete ? "&include_incomplete=true" : "";
                this.nobel = await this.api("/api/nobel?limit=40" + include);
                this.updatedAt.nobel = new Date();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.loading.nobel = false;
            }
        },

        async loadModels() {
            this.loading.models = true;
            try {
                this.models = await this.api("/api/models/comparison");
            } catch (error) {
                this.error = error.message;
            } finally {
                this.loading.models = false;
            }
        },

        async runSearch() {
            if (this.search.query.trim().length < 2) return;
            try {
                const include = this.search.includeService ? "&include_service=true" : "";
                const data = await this.api(
                    "/api/search?q=" + encodeURIComponent(this.search.query) + include
                );
                this.search.items = data.items;
                this.search.done = true;
            } catch (error) {
                this.error = error.message;
            }
        },

        async runLive() {
            this.live.loading = true;
            this.live.error = null;
            this.live.result = null;
            try {
                const data = await this.api("/api/search/live", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ title: this.live.title, author: this.live.author || null }),
                });
                this.live.result = data;
            } catch (error) {
                this.live.error = error.message;
            } finally {
                this.live.loading = false;
            }
        },

        async openExplain(bookId) {
            this.explain.open = true;
            this.explain.loading = true;
            this.explain.error = null;
            this.explain.data = null;
            try {
                this.explain.data = await this.api("/api/explain/" + encodeURIComponent(bookId));
            } catch (error) {
                this.explain.error = error.message;
            } finally {
                this.explain.loading = false;
            }
        },

        async openSeries(bookId, title) {
            this.series.open = true;
            this.series.loading = true;
            this.series.title = title;
            this.series.data = null;
            this.series.error = null;
            try {
                this.series.data = await this.api("/api/books/" + encodeURIComponent(bookId) + "/series");
            } catch (error) {
                this.series.error = error.message;
            } finally {
                this.series.loading = false;
            }
            await this.$nextTick();
            this.renderSeriesChart();
        },

        selectTab(id) {
            this.activeTab = id;
            if (id === "clusters" && !this.clustersLoaded) this.loadClusters();
            if (id === "directions" && !this.directionsLoaded) this.loadDirections();
            if (id === "nobel" && !this.nobel.items.length) this.loadNobel();
            if (id === "models" && !this.models) this.loadModels();
        },

        renderDirectionChart() {
            const canvas = document.getElementById("directionChart");
            if (!canvas || !this.directionDetail) return;
            if (this._charts.direction) this._charts.direction.destroy();
            const books = this.directionDetail.books.slice(0, 8);
            this._charts.direction = new Chart(canvas, {
                type: "bar",
                data: {
                    labels: books.map((book) => book.title.slice(0, 24)),
                    datasets: [{
                        label: "Просмотры",
                        data: books.map((book) => book.views_count),
                        backgroundColor: "#6366f1",
                    }],
                },
                options: {
                    indexAxis: "y",
                    responsive: true,
                    plugins: { legend: { display: false } },
                },
            });
        },

        renderSeriesChart() {
            const canvas = document.getElementById("seriesChart");
            if (!canvas || !this.series.data) return;
            if (this._charts.series) this._charts.series.destroy();
            const points = this.series.data.points || [];
            const unit = this.series.data.unit || "просмотры за день";
            const metric = this.series.data.metric === "mentions" ? "mentions_count" : "views_count";
            this._charts.series = new Chart(canvas, {
                type: "line",
                data: {
                    labels: points.map((point) => this.fmtDateId(point.date_id)),
                    datasets: [{
                        label: unit,
                        data: points.map((point) => point[metric]),
                        borderColor: "#2dd4bf",
                        backgroundColor: "rgba(45, 212, 191, 0.15)",
                        fill: true,
                        pointRadius: 0,
                        tension: 0.25,
                    }],
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                title: (items) => items.length ? items[0].label : "",
                                label: (item) => unit + ": " + this.fmtInt(item.parsed.y),
                            },
                        },
                    },
                    scales: {
                        x: { ticks: { maxTicksLimit: 8 }, title: { display: true, text: "дата" } },
                        y: { beginAtZero: true, title: { display: true, text: "в день" } },
                    },
                },
            });
        },

        fmtDateId(value) {
            const text = String(value || "");
            if (text.length !== 8) return text || "—";
            return text.slice(0, 4) + "-" + text.slice(4, 6) + "-" + text.slice(6, 8);
        },

        seriesCaption() {
            const data = this.series.data;
            if (!data) return "";
            const from = this.fmtDateId(data.date_from);
            const to = this.fmtDateId(data.date_to);
            return "Единица: " + (data.unit || "просмотры за день") +
                " · Период: " + from + " — " + to +
                " · Контур: " + (data.contour || "—");
        },

        seriesSources() {
            const sources = this.series.data?.sources || [];
            return sources.length ? "Источники: " + sources.join(", ") : "";
        },

        statusText() {
            if (this.error) return "Ошибка загрузки";
            if (!this.meta) return "Соединение...";
            return "Срез " + (this.meta.as_of || "—") + " · снимок загружен";
        },

        schemaVersion() {
            return this.meta?.snapshot?.schema_version ?? "—";
        },

        countStream(items, stream) {
            return (items || []).filter((item) => item.stream === stream).length;
        },

        fmt(value, digits = 2) {
            if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
            return Number(value).toFixed(digits);
        },

        fmtInt(value) {
            if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
            return Math.round(Number(value)).toLocaleString("ru-RU");
        },

        streamLabel(stream) {
            return STREAM_LABELS[stream] || stream || "—";
        },

        streamClass(stream) {
            return STREAM_BADGE[stream] || "badge badge-slate";
        },

        streamAccent(stream) {
            return STREAM_ACCENT[stream] || "border-l-slate-500";
        },

        flagLabel(flag) {
            return FLAG_LABELS[flag] || flag;
        },

        fieldLabel(value) {
            if (value === null || value === undefined) return "—";
            const text = String(value).trim();
            const placeholders = ["не определено", "неопределено", "unknown", "none", "null", "n/a", ""];
            if (placeholders.includes(text.toLowerCase())) return "—";
            return text;
        },

        qualityLabel(status) {
            const map = { ok: "литература", non_literary: "нелитературное", service: "служебная запись" };
            return map[status] || this.fieldLabel(status);
        },

        updatedLabel(tab) {
            const value = this.updatedAt[tab];
            if (!value) return "";
            const pad = (n) => String(n).padStart(2, "0");
            return "обновлено в " + pad(value.getHours()) + ":" + pad(value.getMinutes()) + ":" +
                pad(value.getSeconds());
        },

        relevanceBandClass(band) {
            if (band === "high") return "badge badge-teal";
            if (band === "medium") return "badge badge-indigo";
            return "badge badge-slate";
        },

        originBadgeClass(origin) {
            if (origin === "ru_work") return "badge badge-teal";
            if (origin === "ru_source") return "badge badge-amber";
            if (origin === "translated") return "badge badge-indigo";
            return "badge badge-slate";
        },

        relevanceTip(book) {
            const relevance = book?.relevance;
            if (!relevance) return "";
            const parts = (relevance.components || []).map(
                (component) => component.label + " " + component.contribution
            );
            return "Оценка " + relevance.total + " из 100 (" + relevance.band_label + "). " +
                parts.join("; ");
        },

        groupLabel(group) {
            return group.label + " — " + group.count;
        },

        contourNote() {
            const base = "Контур — это доля просмотров, а не язык книги. ";
            if (this.contour === "ru") {
                return base + "RU: книги с долей русскоязычных просмотров выше нуля, рейтинг по RU-просмотрам за 30 дней.";
            }
            if (this.contour === "world") {
                return base + "Мир: книги с долей мировых просмотров выше нуля, рейтинг по мировым просмотрам за 30 дней.";
            }
            return base + "Все контуры: общий рейтинг без фильтра по доле просмотров. Происхождение книги показано отдельной меткой.";
        },

        contourLabel(book) {
            const ru = Math.round((book?.ru_share_30 || 0) * 100);
            return "RU " + ru + "%";
        },

        shareLabel(book) {
            const ru = Math.round((book.ru_share_30 || 0) * 100);
            const world = Math.round((book.world_share_30 || 0) * 100);
            return ru + "% / " + world + "%";
        },

        ruPercent(cluster) {
            const ru = Number(cluster?.ru_views || 0);
            const world = Number(cluster?.world_views || 0);
            const total = ru + world;
            return total > 0 ? Math.round((ru / total) * 100) : 50;
        },

        opinionLine(opinion) {
            if (!opinion) return "нет данных";
            let line = "отзывов " + opinion.reviews_total + ": +" + Math.round(opinion.positive_share) +
                "% / ~" + Math.round(opinion.neutral_share) + "% / -" + Math.round(opinion.negative_share) + "%";
            const sources = opinion.sources || [];
            if (sources.length) {
                line += " · источники: " + sources.join(", ");
            }
            return line;
        },

        explainMeta() {
            const data = this.explain.data;
            if (!data) return "";
            const stream = data.stream ? this.streamLabel(data.stream) : "—";
            return "срез " + (data.as_of || "—") + " · " + stream + " · утверждений " +
                data.claims_verified + "/" + data.claims_total + " · триггеров " + data.trigger_count;
        },

        contrastTerms() {
            const contrast = this.explain.data?.contrast;
            if (!contrast) return [];
            const terms = [];
            const seen = new Set();
            const push = (item) => {
                if (!item || !item.term || seen.has(item.term)) return;
                seen.add(item.term);
                terms.push(item);
            };
            (contrast.book_vs_background || []).forEach(push);
            (contrast.praise_terms || []).forEach(push);
            (contrast.criticism_terms || []).forEach(push);
            return terms.slice(0, 14);
        },

        contrastGroups() {
            const ru = [];
            const en = [];
            this.contrastTerms().forEach((item) => {
                if (item.language === "en") {
                    en.push(item);
                } else {
                    ru.push(item);
                }
            });
            return { ru: ru, en: en };
        },

        regularClaims(section) {
            return (section?.claims || []).filter(
                (claim) => !(claim.evidence || []).some((ev) => ev.source_kind === "review")
            );
        },

        claimKind(claim) {
            const ev = (claim?.evidence || [])[0];
            return ev?.fact_type || "other";
        },

        claimRows(section) {
            const claims = this.regularClaims(section);
            if (section?.code !== "opinions") {
                return claims.map((claim) => ({ header: null, claim }));
            }
            const groups = [
                ["opinion", "Сводка тональности"],
                ["theme", "Темы: что хвалят и что ругают"],
                ["topic", "Темы NMF (ключевые слова)"],
            ];
            const rows = [];
            const used = new Set();
            groups.forEach(([kind, label]) => {
                const items = claims.filter((claim) => this.claimKind(claim) === kind);
                if (!items.length) return;
                rows.push({ header: label, claim: null });
                items.forEach((claim) => {
                    rows.push({ header: null, claim });
                    used.add(claim);
                });
            });
            claims
                .filter((claim) => !used.has(claim) && this.claimKind(claim) !== "contrast")
                .forEach((claim) => rows.push({ header: null, claim }));
            return rows;
        },

        reviewClaims(section) {
            return (section?.claims || []).filter((claim) =>
                (claim.evidence || []).some((ev) => ev.source_kind === "review")
            );
        },

        get rollupSample() {
            const rows = this.rollup.items || [];
            return rows.filter((row) => row.level !== "book").slice(0, 60);
        },

        rollupLabel(row) {
            if (row.level === "total") return "Итого по корпусу";
            if (row.level === "region") return "Регион: " + (row.macro_region || "—");
            if (row.level === "genre") return (row.macro_region || "—") + " / " + (row.genre || "—");
            return row.title || row.book_id || "—";
        },
    };
}
