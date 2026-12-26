# OptCNT Web 工作台

该目录是 OptCNT FastAPI 服务提供的浏览器界面，不是独立的浏览器简化分析器。上传图像由服务端会话调用项目中的同一个 `CNTAnalyzer`，因此桌面端和远端使用同源的预处理、CNT 骨架测量、颗粒识别及统计口径。

## 功能

- 单图上传、自动/手动比例尺、多个 ROI、参数建议和二值/骨架预览。
- 完整 CNT 检测、逐根长度/宽度测量、空间均匀性与团聚分析。
- 深色紧凑颗粒候选识别，提供独立的数量、面积、等效直径、形态和置信度结果。
- 红色颗粒轮廓与 `P1...Pn` 编号视图，以及 JSON、CSV、TXT、CNT PNG、骨架 PNG、颗粒 PNG 导出。
- base 组与实验组批量对比。

颗粒结果不会计入 CNT 数量、分散比例、均匀性或组间五项主指标。单张弱标注样图不足以建立确定的颗粒分类器，当前结果应作为候选复核；外观相似的 CNT 交叉结点仍可能入选。

## 本地启动

从项目根目录运行：

```powershell
pip install -r requirements.txt
pip install -r requirements-web.txt
python -m uvicorn src.webapp.app:app --host 127.0.0.1 --port 8000
```

访问 `http://127.0.0.1:8000`。不能再用单独的静态文件服务器启动 `web/`，因为界面需要 `/api/v1` 下的同源分析 API。

## 远端部署边界

- 原图通过 HTTP(S) 上传到分析服务器；单图保存在内存会话中，批量任务使用受限临时目录。
- 默认单图会话 30 分钟过期。可用 `OPTCNT_SESSION_TTL_SECONDS`、`OPTCNT_MAX_UPLOAD_MB`、`OPTCNT_MAX_SESSIONS`、`OPTCNT_JOB_WORKERS` 等环境变量限制资源。
- 生产环境应使用 HTTPS、反向代理和访问控制，并根据机器内存限制上传大小、会话数及批量并发。
- `OPTCNT_MAX_IMAGE_PIXELS` 控制单张图像像素上限，适用于单图和批量入口。实际配置在 `/api/v1/config` 的 `max_image_pixels` 中返回。应同时评估原始数组、增强图、预处理和检测中间数组的内存占用。
- 云端单图上限为 16,777,216 像素。单进程全部活跃会话合计上限为 33,554,432 像素，由 `OPTCNT_MAX_SESSION_PIXELS` 控制。容量满或另一个前台重型请求正在执行时返回 503，请按 `Retry-After` 等待。已存在的会话保留到主动释放或过期。后台对比任务单独限流，仍可能与前台同时运行。
- 界面从服务端返回的原图尺寸及 ROI 原点计算标尺坐标。旧版界面在服务器缩放预览或裁剪二值图时可能误用预览像素。若曾在此类图上手工标定或框选，建议用原图重新确认。
- 请使用分析响应返回的版本化预览、测量和导出链接。收到 409 时，重新读取当前会话的结果，核实参数后再导出。

可在项目根目录运行 `python -m pytest tests/test_webapp_api.py`。安装 Playwright 和 Chromium 后，可运行 `python tests/browser_coordinates.py`，用合成预览检查缩放和 ROI 坐标转换。
