const { request, baseUrl } = require("../../utils/api");

const STATUS_TEXT = {
  read: "已读取", incomplete: "漏选", correct: "正确", wrong: "错误", blank: "未作答",
  ambiguous: "存疑", erased: "擦不净", "multi-error": "多涂/残迹", "multi-partial": "漏选半对", manual: "人工改判"
};
const ERROR_TYPES = ["漏题", "批改错误", "定位错误", "涂卡识别错误"];
const ERROR_TYPE_TEXT = { "漏题": "漏题", "批改错误": "批改错误", "定位错误": "定位错误",
  "涂卡识别错误": "涂卡识别错误" };

const REASONS = {
  glare: "高光可能遮住笔迹，请核对原卷。",
  alignment: "本列位置不稳定，请核对选项与题号。",
  unclear_secondary: "同题还有一处浅痕，请核对是否擦净或出框。",
  unclear: "有微弱笔迹，请核对是浅涂还是空白。",
  light: "检测到浅涂，按可辨认的选项计分。",
  multiple_or_residue: "同题有多处笔迹，单选题暂按零分。",
  blank: "没有检测到明确笔迹。", filled: "检测到明显填涂。"
};

function present(result) {
  const pending = result.per_question.filter(q => q.status === "ambiguous")
    .sort((a, b) => b.score - a.score);
  result.pending = pending.length;
  result.next = pending.length ? pending[0].qid : "";
  result.per_question.forEach(q => {
    const marked = q.selected.join("") || "空";
    q.display = q.review_kind === "erased" ? "擦不净" :
      marked + (q.mark_reason === "light" && q.status !== "manual" ? "（浅涂）" : "");
  });
  return result;
}

Page({
  data: { focus: null, saving: false, result: null, full: 0, latency: 0, modelVersion: "", annotatedUrl: "",
    reported: false, statusText: STATUS_TEXT, statusText2: { queued: "排队中", imported: "已入标注队列", annotated: "已标注", used_in_ds: "已入训练集" },
    errorTypeText: ERROR_TYPE_TEXT, errorType: "批改错误", note: "",
    priority: 0, feedbackStatus: "queued", rid: "" },

  onLoad(options) {
    this.setData({ rid: options.rid,
      annotatedUrl: `${baseUrl()}/api/records/${options.rid}/annotated` });
    const cached = getApp().pendingGrade;
    getApp().pendingGrade = null;
    const load = cached && cached.id === options.rid && cached.result
      ? Promise.resolve(cached) : request(`/api/records/${options.rid}`);
    load.then((rec) => {
      const full = rec.result.per_question.reduce((s, q) => s + q.score, 0);
      this.setData({ result: present(rec.result), full, elapsed: options.elapsed, latency: rec.latency_ms,
        confirmed: !!rec.confirmed_at, fromModel: (rec.pre_source || "").startsWith("model"),
        quality: rec.quality, wild: rec.template_id === "wild_omr",
        modelVersion: rec.model_version });
    });
  },

  retake() { wx.redirectTo({ url: "/pages/scan/scan?templateId=auto" }); },
  setKey() { wx.navigateTo({ url: "/pages/answers/answers?tid=wild_omr" }); },
  preview() { wx.previewImage({ urls: [this.data.annotatedUrl] }); },

  showBoxes() {
    wx.previewImage({ urls: [`${baseUrl()}/api/records/${this.data.rid}/boxes`] });
  },

  confirmGrade() {
    if (this.data.result.pending) return this.nextPending();
    request(`/api/records/${this.data.rid}/confirm`, { method: "POST" }, 0)
      .then(() => this.setData({ confirmed: true }))
      .catch(() => wx.showToast({ title: "确认失败，请重试", icon: "none" }));
  },

  nextPending() {
    const result = this.data.result;
    this.openQuestion(result.per_question.find(q => q.qid === result.next));
  },

  pick(e) {
    this.openQuestion(this.data.result.per_question[e.currentTarget.dataset.idx]);
  },

  openQuestion(q) {
    if (!q || this.data.saving) return;
    if (!q.labels || !q.labels.length) return this.scoreMenu(q);
    // 先看原片独立选择作答。教师主动展开时才显示参考答案。
    const options = q.labels.map(label => ({ label, on: false }));
    const image = `${baseUrl()}/api/records/${this.data.rid}/questions/${q.qid}/image`;
    this.setData({ focus: { q, options, image, kind: "", showKey: false,
      reason: REASONS[q.mark_reason] || "请按实际笔迹选择作答。",
      machine: (q.machine_selected || q.selected).join("") || "空",
      answer: q.answer.join("") } });
  },

  closeReview() { if (!this.data.saving) this.setData({ focus: null }); },
  toggleKey() { this.setData({ "focus.showKey": !this.data.focus.showKey }); },
  stripFailed() { if (this.data.focus) this.setData({ "focus.failed": true }); },
  zoomStrip() { wx.previewImage({ urls: [this.data.focus.image] }); },

  chooseMark(e) {
    if (this.data.saving) return;
    const { label, kind } = e.currentTarget.dataset;
    const options = this.data.focus.options.map(o => ({
      label: o.label, on: kind ? false : (o.label === label ? !o.on : o.on)
    }));
    this.setData({ "focus.options": options,
      "focus.kind": kind || (options.some(o => o.on) ? "choices" : "") });
  },

  saveMark() {
    const { focus, saving, rid } = this.data;
    if (saving || !focus || !focus.kind) return;
    const { q, kind, options } = focus;
    const selected = options.filter(o => o.on).map(o => o.label);
    this.setData({ saving: true });
    request(`/api/records/${rid}/questions/${q.qid}/review`, {
      method: "POST", data: { kind, selected }
    }, 0).then(rec => {
      this.setData({ focus: null, confirmed: false, result: present(rec.result), editing: q.qid,
        annotatedUrl: `${baseUrl()}/api/records/${rid}/annotated?t=${Date.now()}` });
      wx.showToast({ title: "已复核 " + q.qid, icon: "none" });
    }).catch(() => {}).finally(() => this.setData({ saving: false }));
  },

  scoreOnly() {
    if (this.data.saving) return;
    const q = this.data.focus.q;
    this.closeReview();
    this.scoreMenu(q);
  },

  scoreMenu(q) {
    wx.showActionSheet({
      itemList: [`判满分 ${q.score}`, "判 0 分", "自定义分值"],
      success: ({ tapIndex }) => {
        if (tapIndex === 2) {
          this.customScore(q);
        } else {
          const val = tapIndex === 0 ? q.score : 0;
          this.override(q.qid, val);
        }
      }
    });
  },

  customScore(q) {
    wx.showModal({
      title: `修改 ${q.qid} 得分（满分 ${q.score}）`,
      editable: true, placeholderText: "输入分数",
      success: ({ confirm, content }) => {
        const val = parseFloat(content);
        if (confirm && !isNaN(val)) this.override(q.qid, Math.min(val, q.score));
      }
    });
  },

  override(qid, val) {
    request(`/api/records/${this.data.rid}/override`, {
      method: "POST", data: { [qid]: val }
    }, 0).then((rec) => {
      const full = rec.result.per_question.reduce((s, x) => s + x.score, 0);
      this.setData({ confirmed: false, result: present(rec.result), full, editing: qid,
        annotatedUrl: `${baseUrl()}/api/records/${rec.id}/annotated?t=${Date.now()}` });
    });
  },

  // 错误类型选择 + 可选改正文本 → 反馈回流
  reportError() {
    wx.showActionSheet({
      itemList: ERROR_TYPES,
      success: ({ tapIndex }) => {
        const type = ERROR_TYPES[tapIndex];
        wx.showModal({
          title: "补充说明（可选，如改正答案）",
          editable: true, placeholderText: "例如：第3题应为 B",
          success: ({ confirm, content }) => {
            if (!confirm) return;
            this.doReport(type, content || "");
          }
        });
      }
    });
  },

  doReport(type, note) {
    request(`/api/feedback`, {
      method: "POST",
      header: { "content-type": "application/x-www-form-urlencoded" },
      data: `rid=${this.data.rid}&reason=manual&note=${encodeURIComponent(type + "|" + note)}`
    }, 0).then((d) => this.setData({ confirmed: false, reported: true, priority: d.priority || 2,
      errorType: type, note, feedbackStatus: d.status || (d.labelstudio_task ? "imported" : "queued") }))
      .catch(() => wx.showToast({ title: "上报失败", icon: "none" }));
  },

  exportCsv() {
    wx.setClipboardData({
      data: `${baseUrl()}/api/records/export.csv`,
      success: () => wx.showToast({ title: "CSV 链接已复制", icon: "none" })
    });
  }
});
