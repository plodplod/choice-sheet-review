const { request } = require("../../utils/api");

// 设置选择题模板的参考答案（答题卡本身固定为打印 PDF，不再由小程序设计版式）
function choices(labels, answer) {
  return labels.map(label => ({ label, checked: answer.includes(label) }));
}

Page({
  data: { templates: [], tid: "", name: "", questions: [], saving: false, loaded: false },

  onLoad(options) {
    request("/api/templates").then((d) => {
      const templates = (d || [])
        .filter((t) => t && t.page && (t.regions || []).some((r) => r.options && r.options.length))
        .map((t) => ({ id: t.id, name: t.name || t.id }));
      const tid = (options && options.tid) || (templates[0] && templates[0].id) || "";
      this.setData({ templates, tid });
      if (tid) this.load(tid);
      else this.setData({ loaded: true });
    }).catch(() => this.setData({ loaded: true }));
  },

  pickTemplate(e) {
    const tid = e.currentTarget.dataset.id;
    if (tid === this.data.tid) return;
    this.setData({ tid });
    this.load(tid);
  },

  load(tid) {
    request(`/api/templates/${tid}`).then((tpl) => {
      this.tpl = tpl;
      const questions = (tpl.regions || [])
        .filter((r) => r.options && r.options.length)
        .map((r) => ({
          qid: r.qid, score: r.score || 1, multi: !!r.multi,
          labels: choices(r.options.map(o => o.label), r.answer || []),
          answer: Array.isArray(r.answer) ? r.answer.slice() : []
        }));
      this.setData({ name: tpl.name || tid, questions, loaded: true });
    }).catch(() => {});
  },

  toggle(e) {
    const qi = +e.currentTarget.dataset.qi;
    const label = e.currentTarget.dataset.label;
    const questions = this.data.questions;
    const q = questions[qi];
    if (q.multi) {
      q.answer = q.answer.includes(label)
        ? q.answer.filter((x) => x !== label) : [...q.answer, label];
    } else {
      q.answer = q.answer.length === 1 && q.answer[0] === label ? [] : [label];
    }
    q.labels = choices(q.labels.map(o => o.label), q.answer);
    this.setData({ questions });
  },

  inScore(e) {
    const qi = +e.currentTarget.dataset.qi;
    const questions = this.data.questions;
    questions[qi].score = parseFloat(e.detail.value) || 0;
    this.setData({ questions });
  },

  save() {
    if (!this.tpl || this.data.saving) return;
    const qs = this.data.questions;
    const invalid = qs.find(q => !q.answer.length || !(q.score > 0));
    if (invalid) return wx.showToast({ title: invalid.qid + " 请检查答案和分值", icon: "none" });
    const tpl = JSON.parse(JSON.stringify(this.tpl));
    let qi = 0;
    (tpl.regions || []).forEach((r) => {
      if (r.options && r.options.length) {
        const q = qs[qi++];
        r.answer = (q.answer || []).slice();
        r.score = q.score;
      }
    });
    this.setData({ saving: true });
    request("/api/templates", { method: "POST", data: tpl })
      .then(() => wx.showToast({ title: "参考答案已保存", icon: "success" }))
      .catch(() => {})
      .finally(() => this.setData({ saving: false }));
  }
});
