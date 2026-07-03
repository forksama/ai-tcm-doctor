/* ══════════════════════════════════════════════════════════════════════
 * AI 老中医 · Alpine.js 应用逻辑
 * ══════════════════════════════════════════════════════════════════════ */

// 用 alpine:init 事件在 Alpine 启动前注册 data provider，
// 避免 defer script 加载时序导致的 "app is not defined" 错误。
document.addEventListener('alpine:init', () => {
    console.log('[AI 老中医] Alpine.init fired, registering app data');
    window.Alpine.data('app', () => ({
        // ── 状态 ──────────────────────────────────────────────────
        config: null,
        currentStep: 0,      // 0=欢迎, 1-6=六步
        answers: initAnswers(),
        diagnosis: {
            streaming: false,
            content: '',
            emergency: null,
            timestamp: null,
        },

        // ── 生命周期 ──────────────────────────────────────────────
        async init() {
            try {
                const res = await fetch('/api/config');
                this.config = await res.json();
            } catch (e) {
                alert('无法连接后端服务，请确认 uvicorn 已启动。');
                console.error(e);
            }
        },

        reset() {
            this.currentStep = 0;
            this.answers = initAnswers();
            this.diagnosis = { streaming: false, content: '', emergency: null, timestamp: null };
        },

        // ── 步骤导航 ──────────────────────────────────────────────
        progressSteps() {
            if (!this.config) return [];
            return [
                this.config.chief_complaint.title,
                this.config.basic_profile.title,
                this.config.inspection.title,
                this.config.palpation.title,
                this.config.inquiry.title,
                this.config.diagnosis.title,
            ];
        },

        progressStateClass(stepNum) {
            if (stepNum < this.currentStep) return 'done';
            if (stepNum === this.currentStep) return 'current';
            return 'pending';
        },

        canProceed() {
            const s = this.currentStep;
            if (s === 1) {
                const cc = this.answers.chief_complaint;
                if (!cc) return false;
                if (cc.value === 'other') return this.answers.custom_complaint.trim().length > 0;
                return true;
            }
            // Step 2: 核心 4 项必答（gender / age_range / body_type / duration）；
            // 安全类字段（pregnancy/chronic/meds/allergies/weight）建议但不强制。
            if (s === 2) {
                const core = ['gender', 'age_range', 'body_type', 'duration'];
                return core.every(k => this.answers.basic_profile[k] !== undefined
                                   && this.answers.basic_profile[k] !== '');
            }
            if (s === 3) {
                const core = ['tongue_color', 'coating', 'shape'];
                return core.every(k => this.answers.inspection[k]);
            }
            if (s === 4) {
                const core = ['limb_temp', 'cold_heat', 'energy'];
                return core.every(k => this.answers.palpation[k]);
            }
            if (s === 5) {
                const required = this.getInquiryQuestions().length;
                const filled = Object.values(this.answers.inquiry).filter(v => {
                    if (Array.isArray(v)) return v.length > 0;
                    return v !== null && v !== undefined && v !== '';
                }).length;
                return filled >= Math.min(required, 3);
            }
            return true;
        },

        nextStep() {
            if (this.currentStep === 5) {
                this.currentStep = 6;
                this.submitDiagnosis();
                return;
            }
            if (this.currentStep < 6) this.currentStep++;
            window.scrollTo({ top: 0, behavior: 'smooth' });
        },

        prevStep() {
            if (this.currentStep > 0) this.currentStep--;
            window.scrollTo({ top: 0, behavior: 'smooth' });
        },

        // ── 选项渲染辅助 ──────────────────────────────────────────
        normalizeOptions(options) {
            // YAML 里选项可以是字符串（{value: '偏瘦'} 简写）或 {value, label} dict
            if (!options) return [];
            return options.map(o => (typeof o === 'string' ? { value: o, label: o } : o));
        },

        fieldVisible(field, stepKey) {
            // 支持 show_if 中的两种取值：
            //   {gender: female}                          → 精确匹配
            //   {age_range: ["18_30", "30_50"]}          → 数组表示 in-list
            // 依赖字段必须已经在同一步或之前步骤答过，且落在 basic_profile 里
            if (!field.show_if) return true;
            for (const [k, v] of Object.entries(field.show_if)) {
                const answered = this.answers.basic_profile[k]?.value;
                if (answered === undefined || answered === null) return false;
                if (Array.isArray(v)) {
                    if (!v.includes(answered)) return false;
                } else {
                    if (answered !== v) return false;
                }
            }
            return true;
        },

        filteredChiefComplaints() {
            if (!this.config) return [];
            return this.config.chief_complaint.options.filter(opt => {
                if (!opt.show_if) return true;
                // 主诉在 basic_profile 之前，show_if 里的性别其实还没答
                // 简化处理：忽略 show_if 里的性别过滤（都显示）
                return true;
            });
        },

        // ── 选择处理 ──────────────────────────────────────────────
        selectChiefComplaint(opt) {
            this.answers.chief_complaint = { value: opt.value, label: opt.label };
            if (opt.value !== 'other') this.answers.custom_complaint = '';
        },

        selectField(stepKey, fieldId, opt, multi = false) {
            if (multi) {
                const current = Array.isArray(this.answers[stepKey][fieldId])
                    ? this.answers[stepKey][fieldId] : [];
                const idx = current.findIndex(x => x.value === opt.value);
                if (idx >= 0) current.splice(idx, 1);
                else current.push({ value: opt.value, label: opt.label });
                this.answers[stepKey][fieldId] = [...current];
            } else {
                this.answers[stepKey][fieldId] = { value: opt.value, label: opt.label };
            }
        },

        isFieldSelected(stepKey, fieldId, opt, multi) {
            const v = this.answers[stepKey][fieldId];
            if (multi) return Array.isArray(v) && v.some(x => x.value === opt.value);
            return v?.value === opt.value;
        },

        // ── 十问动态分支 ──────────────────────────────────────────
        getInquiryQuestions() {
            if (!this.config?.inquiry?.branches) return [];
            const cc = this.answers.chief_complaint?.value;
            const branches = this.config.inquiry.branches;
            return branches[cc] || branches.default || [];
        },

        // ── 提交 & SSE 流式接收 ──────────────────────────────────
        buildPayload() {
            return {
                chief_complaint: this.answers.chief_complaint,
                custom_complaint: this.answers.custom_complaint || '',
                basic_profile: this.answers.basic_profile,
                inspection: this.answers.inspection,
                palpation: this.answers.palpation,
                inquiry: this.answers.inquiry,
            };
        },

        async submitDiagnosis() {
            this.diagnosis.streaming = true;
            this.diagnosis.content = '';
            this.diagnosis.emergency = null;
            this.diagnosis.timestamp = new Date();

            try {
                const res = await fetch('/api/diagnose', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(this.buildPayload()),
                });
                if (!res.ok) throw new Error(`HTTP ${res.status}`);

                const reader = res.body.getReader();
                const decoder = new TextDecoder();
                let buffer = '';

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    buffer += decoder.decode(value, { stream: true });
                    let idx;
                    while ((idx = buffer.indexOf('\n\n')) !== -1) {
                        const chunk = buffer.slice(0, idx);
                        buffer = buffer.slice(idx + 2);
                        this.handleSSE(chunk);
                    }
                }
            } catch (e) {
                console.error(e);
                this.diagnosis.content = '⚠️ 生成失败：' + e.message + '\n\n请确认 Ollama 服务与 qwen3-tcm 模型可用。';
            } finally {
                this.diagnosis.streaming = false;
            }
        },

        handleSSE(chunk) {
            let event = 'message';
            let dataStr = '';
            for (const line of chunk.split('\n')) {
                if (line.startsWith('event: ')) event = line.slice(7).trim();
                else if (line.startsWith('data: ')) dataStr += line.slice(6);
            }
            if (!dataStr) return;

            // All events now carry JSON-encoded payload (fix for SSE '\n' framing bug)
            let parsed;
            try { parsed = JSON.parse(dataStr); }
            catch (e) { console.error('SSE parse error:', e, dataStr); return; }

            if (event === 'token') {
                this.diagnosis.content += parsed;
            } else if (event === 'emergency') {
                this.diagnosis.emergency = parsed;
            } else if (event === 'error') {
                this.diagnosis.content = '⚠️ 错误：' + (parsed?.message || dataStr);
            } else if (event === 'done') {
                this.diagnosis.streaming = false;
            }
        },

        // ── 渲染辅助 ──────────────────────────────────────────────
        renderPrescription() {
            // 把 【标签】 转成 <h3>，其他按段落，去掉 <think></think> 空块
            let text = (this.diagnosis.content || '')
                .replace(/<think>[\s\S]*?<\/think>/g, '')
                .trim();
            // 【xxx】 → <h3>xxx</h3>
            text = text.replace(/【(.+?)】/g, '</p><h3>$1</h3><p>');
            text = '<p>' + text + '</p>';
            // 简单列表：- xxx 或 数字. xxx
            text = text.replace(/<p>([\s\S]*?)<\/p>/g, (m, body) => {
                if (/^\s*[-•]\s+/m.test(body) || /^\s*\d\.\s+/m.test(body)) {
                    const items = body.split(/\n+/).filter(x => x.trim());
                    return '<ul>' + items.map(x => '<li>' + x.replace(/^\s*[-•]\s+/, '').replace(/^\s*\d\.\s+/, '') + '</li>').join('') + '</ul>';
                }
                return '<p>' + body.trim().replace(/\n+/g, '<br>') + '</p>';
            });
            // 去除空段
            text = text.replace(/<p>\s*<\/p>/g, '');
            return text;
        },

        renderEmergencyBody() {
            const body = this.diagnosis.emergency?.body || '';
            return body
                .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
                .replace(/\n\n/g, '</p><p>')
                .replace(/\n/g, '<br>')
                .replace(/^/, '<p>')
                .replace(/$/, '</p>');
        },

        formattedTimestamp() {
            const d = this.diagnosis.timestamp || new Date();
            return d.getFullYear() + '.' +
                String(d.getMonth() + 1).padStart(2, '0') + '.' +
                String(d.getDate()).padStart(2, '0');
        },

        // ── 急诊操作 ──────────────────────────────────────────────
        handleEmergencyAction(action) {
            if (action.action === 'tel') {
                window.location.href = 'tel:' + action.value;
            } else if (action.action === 'bypass') {
                if (action.confirm) {
                    if (!confirm('急诊症状建议立即就医。您确认要继续中医咨询吗？')) return;
                }
                this.diagnosis.emergency = null;
                this.submitDiagnosis();  // 重试，此时会走 LLM
            }
        },

        // ── 复制报告 ──────────────────────────────────────────────
        async copyPrescription() {
            const text = (this.diagnosis.content || '').replace(/<think>[\s\S]*?<\/think>/g, '').trim();
            try {
                await navigator.clipboard.writeText(text);
                alert('已复制到剪贴板');
            } catch (e) {
                alert('复制失败：' + e.message);
            }
        },
    }));
});

function initAnswers() {
    return {
        chief_complaint: null,
        custom_complaint: '',
        basic_profile: {},
        inspection: {},
        palpation: {},
        inquiry: {},
    };
}

console.log('[AI 老中医] app.js loaded, waiting for alpine:init');
