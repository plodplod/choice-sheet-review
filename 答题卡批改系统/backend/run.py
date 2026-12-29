# -*- coding: utf-8 -*-
"""启动入口: python run.py"""
import uvicorn

if __name__ == "__main__":
    # 0.0.0.0 便于局域网真机调试；上线时由云托管容器直接运行
    uvicorn.run("app.main:app", host="0.0.0.0", port=8100, reload=False)
