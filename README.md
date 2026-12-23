# 《明日方舟 AI 伴随语音引擎》（PRTS 语音伴随引擎）

一款面向《明日方舟》剧情阅读体验的 **纯视觉、内存零侵入、全离线** AI 伴随配音工具链，采用「仓鼠控制台 + 贴边 PRTS 悬浮球」双态桌面交互。

> **免责与合规声明**
> - 本项目采用 **AGPL-3.0** 开源协议（详见 [LICENSE](LICENSE)），仅供技术交流与学习，严禁商业变现及语音包买卖。
> - **严格工具链中立**：本仓库及发行包**绝不包含、不托管、不索引**任何官方干员原声采样、声线克隆权重或成品 `.akv` / `.vmod` 语音包。
> - **内存与输入零侵入**：全程不读写/不注入游戏内存、不拦截网络封包、不使用全局键鼠钩子与模拟输入；界面常驻 AI 合规水印，所有输出 `.ogg` 音频均强制写入 `Copyright="AI Generated"` 元数据水印。

---

## 核心特性

### 1. 双轨离线缓存挂机
- **轨道一 · 后台极速挂机（数据流）**：一键拉取 `ArknightsGameData` 全游戏主线/活动/干员密录在线目录（内置国内直连优选多镜像自动故障转移，亦支持自定义剧情镜像源及连接有效性检测，全部失效时自动回退 PRTS Cargo 兜底），按需下载 `.txt` 剧本并并发合成 `.ogg` 语音缓存，支持断点续挂、零重复渲染与一键完整性校验补录。
- **轨道二 · Log 视觉挂机（屏幕捕获）**：针对新上线活动或本地未收录剧情，打开游戏内 Log 界面即可通过纯视觉 OCR 异步捕获并合成语音，支持事前自定义分组命名。

### 2. 双树管理与自由整理
- **📄 文本树 / 🎙️ 语音树**：支持单删与勾选批量删除（均带中文二次确认；文本树仅删剧本、语音树仅删 `.ogg` 与数据库缓存，互不误伤）。
- **Log 捕获语音专属管理**（官方 `ArknightsGameData` 关卡严格保持只读与命名隔离）：
  - 自定义中文显示别名（底层 `log_cap_*` ID 独立隔离，绝不与官方剧情 ID 冲突）。
  - **长按自由拖拽排序**、**双层文件夹（抽屉）** 归档与 **一键整理**（文件夹置前，删除文件夹自动安全回迁音频）。
  - 双击打开 **剧情明细编辑器**：支持按具体 `#` 序号位置添加台词、双击 `#` 列直接改位（自动让位与补位）、编辑单句、单删与批量删除，以及离线待合成补录。

### 3. 实时纯视觉伴随、智能角色路由与通用音色复刻
- **贴边 PRTS 悬浮球 + 剧情回顾抽屉**：2 秒无操作自动边缘磁吸折叠；展开后可一键开启/停止实时伴随或单句点播复读。
- **精细化角色表与一键导入**：支持一键同步 PRTS 性别/立绘元数据、**一键无损导入有语音干员**并自动配对性别；立绘不同动作/表情自动归并去重；角色表按 **中文拼音 → 英文 → 数字** 排序并启用分页轻量渲染，支持单删/批量删除、快速性别切换、音色手动锁定/解锁与语速步进微调。
- **参考音频管理（严格工具链中立）**：支持拖拽外部音频文件认领、最近下载音频快速认领、本地语音目录纯离线扫描绑定，以及用户自行配置自定义远程参考音频源（内置功能级连通性测试）。
- **多协议语音合成与 7 厂商通用音色复刻**：
  - **L1 本地离线**：内置 `Kokoro-82M v1.1-zh` 百余中文音色与群演防撞声混音（`zf/zm`）。
  - **L2 本地零样本**：支持本地 **GPT-SoVITS v2** 零样本直绑参考音频。
  - **L3 云端多厂商合成与复刻**：原生支持 **MiniMax T2A v2**（国内 `api.minimaxi.com` / 国际 `api.minimax.io`）、**阿里云百炼 Qwen-TTS（DashScope）**、**硅基流动 SiliconFlow**、**火山引擎豆包**、**Fish Audio**、**ElevenLabs** 及 **OpenAI TTS 兼容协议**，支持在角色表内按当前厂商自动切换单角色/批量一键复刻与 `voice_id` 透传（API Key 仅使用 Windows DPAPI 加密存储于本机）。
- **退出保护**：点击控制台关闭按钮时可自由选择 **后台运行（保留悬浮球）**、**完全退出** 或 **取消**。

### 4. 四套原创 PRTS 视觉主题与专属应用图标
- `源石星图`（纯代码矢量绘制六边形晶格、等高线与星轨，默认主题）
- `炎国水墨`（原创大留白宣纸水墨远山与梅枝）
- `孤星穹顶`（原创深空鎏金天文星盘）
- `雪境冰晶`（原创雪峰薄雾与折射冰晶）

---

## 架构说明（双隔离运行环境）

为彻底避免 PyTorch 与 PaddlePaddle 的 CUDA/MKL DLL 冲突，项目采用**一主二副双隔离进程架构**：

- **`.venv-main`（主程序进程）**：PySide6 双态 UI、PaddleOCR 视觉识别、OpenCV/mss 屏幕捕获、SQLite WAL 缓存库、`sounddevice` / `mutagen` 播放与水印写入。
- **`.venv-tts`（独立 TTS 算力后端）**：FastAPI + Uvicorn + Kokoro-82M `v1.1-zh`（内置 100+ 中文音色与原生混音/变速），以及按需独立拉起的 `InternVL2.5-1B`（可选性别兜底）。与主程序通过本地 HTTP API（默认 `http://127.0.0.1:18765`）通信，故障完全隔离。
- **`data/`（运行态数据目录，已在 `.gitignore` 中排除）**：存放 `arknights_voice.db`、`config.json`、`cache/`、`ref_audio/`、`remote_scripts/` 与 `logs/`。

---

## 快速开始

> **安装前提醒（杀毒软件与权限说明）**
> - 本项目为纯明文开源脚本、未购买商业数字签名；首次安装依赖（PyTorch / PySide6 / PaddleOCR）会从官方/国内镜像下载并释放大量 `.dll` / `.exe`，**360、火绒等安全软件可能误判拦截**。建议安装环境前先临时关闭杀毒软件，或将本软件文件夹加入信任区。
> - **无需管理员权限**，解压到普通目录（请勿放到 `C:\Program Files\`）直接双击使用即可；仅当模拟器/游戏本身强制以管理员身份运行、导致悬浮球被压在游戏窗口下方时，才建议取消模拟器管理员运行或对等提权。

### 1. 首次启动自动部署（Windows 10/11，Python 3.10 ~ 3.12）

**最简方式**：直接双击根目录的 **`启动PRTS语音伴随引擎.bat`**！
- 首次启动检测到 `.venv-main` / `.venv-tts` 尚未就绪时，程序会自动探测本机 Python 3.10~3.12（若未安装则自动尝试通过 Windows `winget` 安装 Python 3.12），随后自动检测 NVIDIA 显卡与本地模型，优先走国内镜像（清华 PyPI + 上海交大 / 南京大学 PyTorch 镜像）自动创建双隔离虚拟环境；若本地未检测到**免费离线配音模型（Kokoro-82M）**，还会询问是否顺手从国内 ModelScope 镜像一键下载（约 363 MB，仅打算用云端付费 API 可选 N），部署完成后**自动拉起主程序**。
- 后续每次启动均走快速通道，无黑框直接秒启。

如需手动自定义部署（如强制切换 CPU / CUDA 或重新安装），可双击 **`安装运行环境.bat`** 或在终端执行：

```powershell
# 无人值守自动部署（与首次启动一致）
python scripts\setup_envs.py --auto

# 交互式安装（自选 NVIDIA CUDA / 纯 CPU、清华镜像与 VLM 依赖）
python scripts\setup_envs.py

# 非交互一键安装示例（纯 CPU + 清华镜像）
python scripts\setup_envs.py --device cpu --mirror tuna

# NVIDIA CUDA (cu126) + 清华镜像 + VLM 依赖
python scripts\setup_envs.py --device cu126 --mirror tuna --with-vlm
```

> 请勿将 `.venv-main` 与 `.venv-tts` 合并为同一个虚拟环境。

### 2. 下载开源模型权重

将公开开源模型放入项目根目录下的 `models/` 目录（也可通过环境变量 `PRTS_MODELS_ROOT` 或设置页指定路径）：

```text
models/
├── Kokoro-82M/                 # [免费离线配音，~363 MB，Apache-2.0] 装好后无需联网/买额度，自带 100+ 中文声线离线配音
│   ├── config.json
│   ├── kokoro-v1_1-zh.pth
│   └── voices/*.pt
├── paddleocr/                  # [画面识字，Apache-2.0] 用于识别游戏里的剧情字幕、角色名与 Log 文本
│   ├── det/                    # PP-OCRv6_medium_det_infer (inference.json + inference.pdiparams)
│   └── rec/                    # PP-OCRv6_medium_rec_infer (inference.json + inference.pdiparams)
└── InternVL2.5-1B/             # [可选 · 看图辨性别，~1.8 GB，MIT] 遇到陌生 NPC 时看立绘自动判断男女防止配错音色（不装也能正常使用）
```

开源权重官方来源（均遵守各模型原始开源协议，详见 [env_manifest.json](env_manifest.json)）：
- **Kokoro-82M v1.1-zh**：[Hugging Face](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) / [ModelScope](https://modelscope.cn/models/hexgrad/Kokoro-82M-v1.1-zh)
- **PaddleOCR PP-OCRv6**：[PaddleOCR 官方仓库](https://github.com/PaddlePaddle/PaddleOCR)
- **InternVL2.5-1B（可选）**：[Hugging Face](https://huggingface.co/OpenGVLab/InternVL2_5-1B) / [ModelScope](https://modelscope.cn/models/OpenGVLab/InternVL2_5-1B)

> 同时兼容旧开发目录结构（同级 `../模型/语音模型/Kokoro-82M`、`../模型/视觉模型/PaddleOCR/...`、`../模型/视觉模型/InternVL2.5 1B`）。

### 3. 启动程序与创建桌面图标

- **日常启动**：直接双击根目录的 **`启动PRTS语音伴随引擎.bat`**（首次启动自动部署环境，部署完成后自动无黑框启动主程序并按配置拉起本地 L1 后端）。
- **创建带图标桌面快捷方式**：双击根目录的 **`创建桌面快捷方式.bat`**，即可在桌面生成带专属 PRTS 图标的快捷方式。
- **命令行手动启动**：

```powershell
# 启动主程序
.\.venv-main\Scripts\python.exe run_app.py

# （可选）单独手动启动 TTS 算力后端
.\.venv-tts\Scripts\python.exe run_tts_backend.py --host 127.0.0.1 --port 18765 --device auto
```

---

## 运行自动化测试

```powershell
# 1. 主程序全套核心与 UI 回归测试（全隔离 tmp_path，不依赖 GPU 与本地模型）
$env:QT_QPA_PLATFORM="offscreen"; $env:QT_QPA_FONTDIR="C:\Windows\Fonts"
.\.venv-main\Scripts\python.exe -m pytest tests --ignore=tests/test_tts_backend.py --ignore=tests/test_vlm_gender_routing.py --ignore=tests/test_phase3_vision.py --ignore=tests/test_subtitle_and_decision.py -v

# 2. 独立 TTS 后端契约与 Kokoro 混音测试（在 .venv-tts 中执行）
.\.venv-tts\Scripts\python.exe -m pytest tests\test_tts_backend.py -v
```

> 实机截图视觉测试（`test_phase3_vision.py`、`test_subtitle_and_decision.py`、`test_vlm_gender_routing.py`）支持通过环境变量 `PRTS_TEST_MEDIA_ROOT` 指定本地游戏实机截图目录；未配置时自动安全跳过。

---

## 开源分发建议

- **Git 源码仓库**：仅提交本仓库干净源码（`.gitignore` 已自动排除 `data/`、`.venv-*`、`models/`、`__pycache__/`）。
- **便携整合包分发**：请勿直接打包本机 `.venv-*`（含本机绝对路径），亦不建议用 PyInstaller 合并双环境；如需提供免配置整合包，推荐使用 Python Embeddable 便携版封装双环境 + `Kokoro-82M` + `PaddleOCR` 打包为 `.7z` 分卷，并将 `InternVL2.5-1B` 作为可选扩展包提供。
