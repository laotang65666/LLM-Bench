# 第三方组件

本仓库自带若干前端资源，以便离线运行。这里记录来源与许可，便于分发时核对。

| 组件 | 位置 | 许可 | 说明 |
| --- | --- | --- | --- |
| Apache ECharts 5.5.1 | `src/llm_bench/static/echarts.min.js` | Apache-2.0 | 官方发行版，文件头保留 Apache 许可证横幅。上游 NOTICE 见 <https://github.com/apache/echarts> |
| Saira 可变字体 | `src/llm_bench/static/ef/fonts/Saira.ttf` | SIL Open Font License 1.1 | 完整许可文本随附于同目录 `Saira-OFL.txt` |
| Endfield 风格组件套件 | `src/llm_bench/static/ef/`（`endfield.css`、`fx.js`、`variant.js`、`contours/`） | 按其自带说明可自由使用 | 界面外观参考《明日方舟：终末地》的结构习惯，**未使用任何游戏素材**：无官方字体、图标、立绘、截图或文案 |

界面用到的字体之外，中文一律回落到系统黑体（Windows 为微软雅黑，Linux 建议 Noto Sans CJK），不随仓库分发。

导入的 Python 依赖见 `pyproject.toml`：运行时仅 `httpx`；`test` / `api` / `yaml` / `monitor` 为可选附加项。
