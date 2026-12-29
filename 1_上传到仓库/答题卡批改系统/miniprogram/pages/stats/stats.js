const { request } = require("../../utils/api");

Page({
  data: { reports: [] },
  onShow() {
    request("/api/templates").then((tpls) => {
      const nameMap = {};
      tpls.forEach((t) => { nameMap[t.id] = t.name; });
      return request("/api/stats/questions").then((stats) => {
        const reports = stats.map((s) => {
          const qs = s.questions.map((q) => ({
            ...q,
            wrong_rate: Math.round(q.wrong_rate * 1000) / 1000,
            typeSummary: Object.entries(q.error_types)
              .map(([k, v]) => `${k}×${v}`).join(" ")
          }));
          return {
            template_id: s.template_id,
            name: nameMap[s.template_id] || s.template_id,
            records: s.records,
            questions: qs,
            top1: qs.length && qs[0].wrong > 0 ? qs[0].qid.replace("q", "") : ""
          };
        }).filter((r) => r.questions.length);
        this.setData({ reports });
      });
    }).catch(() => wx.showToast({ title: "后端未连接", icon: "none" }));
  }
});
