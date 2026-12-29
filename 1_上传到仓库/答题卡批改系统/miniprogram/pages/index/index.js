const { request } = require("../../utils/api");

const STATUS_LABEL = { queued: "排队中", imported: "已入队列", annotated: "已标注", used_in_ds: "已入训练集" };

Page({
  data: { templates: [], stats: false, statsArr: [] },
  onShow() {
    request("/api/templates").then((d) => this.setData({ templates: d }))
      .catch(() => wx.showToast({ title: "后端未连接", icon: "none" }));
    request("/api/feedback/stats").then((s) => {
      const statsArr = Object.entries(s).map(([k, v]) => ({ k: STATUS_LABEL[k] || k, v }));
      this.setData({ stats: statsArr.length > 0, statsArr });
    }).catch(() => {});
  },
  goAnswers() { wx.navigateTo({ url: "/pages/answers/answers" }); },
  goStats() { wx.navigateTo({ url: "/pages/stats/stats" }); },
  goScan(e) { wx.navigateTo({ url: `/pages/scan/scan?templateId=${e.currentTarget.dataset.id}` }); }
});
