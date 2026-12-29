const { gradeSheet, request, preparePhoto } = require("../../utils/api");

Page({
  data: { photo: "", compress: false, stage: "", uploading: false, templateId: "",
          models: [], modelIdx: -1, modelName: "默认版本" },
  onLoad(options) { this.setData({ templateId: options.templateId || "auto" }); },

  // 模型版本选择（默认版本 / registry 里的任一版本，可 A/B 对比）
  pickModel() {
    request("/api/models").then((reg) => {
      const items = ["默认版本"];
      reg.versions = reg.versions.filter(v => v.classes && v.classes.join(",") === "anchor,bubble");
      reg.versions.forEach((v) => items.push(v.version));
      this.setData({ models: reg.versions });
      wx.showActionSheet({
        itemList: items,
        success: ({ tapIndex }) => {
          this.setData({ modelIdx: tapIndex - 1,
            modelName: tapIndex === 0 ? "默认版本" : reg.versions[tapIndex - 1].version });
        }
      });
    }).catch(() => wx.showToast({ title: "获取模型列表失败", icon: "none" }));
  },

  toggleCompress(e) { this.setData({ compress: e.detail.value }); },

  takePhoto() {
    if (this.data.uploading) return;
    wx.chooseMedia({
      count: 1, sizeType: ["original"], mediaType: ["image"], sourceType: ["camera", "album"],
      success: (res) => this.setData({ photo: res.tempFiles[0].tempFilePath })
    });
  },

  submit() {
    if (this.data.uploading) return;
    const { models, modelIdx } = this.data;
    const modelVersion = modelIdx >= 0 && models[modelIdx] ? models[modelIdx].version : "";
    const start = Date.now();
    const { photo, compress, templateId } = this.data;
    this.setData({ uploading: true, stage: "准备图片" });
    preparePhoto(photo, compress).then(file => {
      const ready = Date.now();
      this.setData({ stage: "正在上传" });
      return gradeSheet(file, templateId, modelVersion, progress => {
        this.setData({ stage: progress >= 100 ? "正在批改" : "上传 " + progress + "%" });
      }).then(rec => {
        const elapsed = Date.now() - start;
        console.info("批改耗时", { preparedMs: ready - start, elapsed, compressed: file !== photo,
          bytes: rec.input_bytes, serverMs: rec.timing_ms });
        getApp().pendingGrade = rec;
        wx.redirectTo({ url: `/pages/result/result?rid=${rec.id}&elapsed=${elapsed}` });
      });
    })
      .catch(err => wx.showModal({ title: err.retake ? "建议重新拍摄" : "未能批改",
        content: err.message || "请检查网络后重试", showCancel: !!err.retake,
        confirmText: err.retake ? "重新拍摄" : "知道了",
        success: (res) => { if (res.confirm && err.retake) this.takePhoto(); } }))
      .finally(() => this.setData({ uploading: false }));
  }
});
