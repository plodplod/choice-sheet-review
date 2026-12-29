// Run with Node.js. No network or WeChat account required.
const assert = require("node:assert/strict");
const app = {globalData:{baseUrl:"http://localhost"}};
global.getApp = () => app;
let page, modal, nav, posted;
global.Page = spec => {
  page = spec;
  page.setData = patch => Object.assign(page.data, patch);
};
global.wx = {
  navigateTo: ({url}) => nav=url, redirectTo: ({url}) => nav=url,
  showModal: data => modal=data,
  uploadFile: data => {
    posted = data.formData;
    data.success({statusCode:422,data:JSON.stringify({detail:"请重拍：避免反光"})});
  },
};
const tick = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  require("../../miniprogram/pages/index/index");
  page.goScan({currentTarget:{dataset:{id:"auto"}}});
  assert.match(nav,/templateId=auto/);
  require("../../miniprogram/pages/scan/scan");
  page.onLoad({});
  page.submit();
  await tick();
  assert.equal(posted.template_id,"auto");
  assert.equal(modal.confirmText,"重新拍摄");
  assert.equal(page.data.uploading,false);
  require("../../miniprogram/pages/result/result");
  app.pendingGrade={id:"t",template_id:"wild_omr",quality:{reasons:["高光"]},
    result:{read_only:true,total:null,per_question:[
      {qid:"q2",selected:["C"],status:"ambiguous",labels:["A","B","C","D","E"],answer:[],score:1}
    ]}};
  page.onLoad({rid:"t"});
  await tick();
  assert.equal(page.data.result.total,null);
  assert.equal(page.data.wild,true);
  assert.equal(page.data.result.next,"q2");
  page.nextPending();
  assert.equal(page.data.focus.options.length,5);
  page.setKey();
  assert.match(nav,/tid=wild_omr/);
  page.retake();
  assert.match(nav,/templateId=auto/);
  console.log("OK: auto route, retake, read-only review, answer settings");
})().catch(e=>{console.error(e); process.exitCode=1;});
