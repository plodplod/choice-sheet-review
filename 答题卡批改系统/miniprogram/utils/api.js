// 封装与后端的 HTTP 交互（超时/错误提示健壮化）
function baseUrl() {
  return getApp().globalData.baseUrl;
}

function request(path, options = {}, retries = 1) {
  return new Promise((resolve, reject) => {
    wx.request({
      url: baseUrl() + path,
      method: options.method || "GET",
      data: options.data || {},
      timeout: 15000,
      header: options.header || { "content-type": "application/json" },
      success: (res) => {
        if (res.statusCode < 300) return resolve(res.data);
        if (res.statusCode >= 500 && retries > 0)   // 5xx 简单重试一次
          return resolve(request(path, options, retries - 1));
        wx.showToast({ title: (res.data && res.data.detail) || `请求失败 ${res.statusCode}`, icon: "none" });
        reject(res);
      },
      fail: (err) => {
        if (retries > 0) return resolve(request(path, options, retries - 1));
        wx.showToast({ title: "网络异常，请检查后端连接", icon: "none" });
        reject(err);
      }
    });
  });
}

// 上传答题卡照片进行识别批改
// 仅对长边超限的 JPEG 做一次等比压缩。失败或 API 不可用时保留原片。
function preparePhoto(src, enabled) {
  if (!enabled || !wx.compressImage) return Promise.resolve(src);
  return new Promise(resolve => {
    const fallback = () => resolve(src);
    wx.getImageInfo({
      src, fail: fallback,
      success({ width, height, type }) {
        const scale = 2048 / Math.max(width, height);
        if (scale >= 1 || !["jpg", "jpeg"].includes(type)) return fallback();
        wx.compressImage({
          src, quality: 85,
          compressedWidth: Math.round(width * scale),
          compressedHeight: Math.round(height * scale),
          success: res => resolve(res.tempFilePath || src), fail: fallback
        });
      }
    });
  });
}

function gradeSheet(filePath, templateId, modelVersion, onProgress) {
  return new Promise((resolve, reject) => {
    const task = wx.uploadFile({
      url: `${baseUrl()}/api/grade`,
      filePath,
      name: "image",
      timeout: 60000,
      formData: { template_id: templateId, model_version: modelVersion || "", compact: "true" },
      success: (res) => {
        try {
          const data = JSON.parse(res.data);
          if (res.statusCode === 200 && data.id) return resolve(data);
          const error = new Error(typeof data.detail === "string" ? data.detail : "请检查照片和参考答案");
          error.retake = res.statusCode === 422 && error.message.startsWith("请重拍");
          reject(error);
        } catch (e) { reject(new Error("服务响应异常，请重试")); }
      },
      fail: reject
    });
    if (onProgress && task && task.onProgressUpdate) {
      task.onProgressUpdate(({ progress }) => onProgress(progress));
    }
  });
}

module.exports = { request, gradeSheet, baseUrl, preparePhoto };
