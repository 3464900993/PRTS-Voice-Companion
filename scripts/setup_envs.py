"""One-click isolated dual-venv setup script for open-source users (.venv-main + .venv-tts).

Usage:
    python scripts/setup_envs.py --auto               # Unattended first-run auto-deploy
    python scripts/setup_envs.py                      # Interactive setup
    python scripts/setup_envs.py --device cpu --mirror tuna
    python scripts/setup_envs.py --device cu126 --with-vlm
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
TUNA_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
PYTORCH_CU126_INDEX = "https://download.pytorch.org/whl/cu126"
PYTORCH_CU124_INDEX = "https://download.pytorch.org/whl/cu124"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

KOKORO_MODELSCOPE_FILES_API = (
    "https://modelscope.cn/api/v1/models/hexgrad/Kokoro-82M-v1.1-zh/repo/files?Revision=master&Recursive=True"
)
KOKORO_MODELSCOPE_BASE = "https://modelscope.cn/models/hexgrad/Kokoro-82M-v1.1-zh/resolve/master"
KOKORO_HFMIRROR_VOICES_API = "https://hf-mirror.com/api/models/hexgrad/Kokoro-82M-v1.1-zh/tree/main/voices"
KOKORO_HFMIRROR_BASE = "https://hf-mirror.com/hexgrad/Kokoro-82M-v1.1-zh/resolve/main"
KOKORO_WEIGHT_SHA256 = "b1d8410fa44dfb5c15471fd6c4225ea6b4e9ac7fa03c98e8bea47a9928476e2b"


@dataclass(frozen=True)
class PyTorchMirror:
    url: str
    label: str
    flavor: str
    domestic: bool = False
    needs_extra_pypi: bool = False


def pytorch_index_candidates(device: str, mirror: str = "tuna") -> list[PyTorchMirror]:
    """Return ordered PyTorch wheel index candidates, preferring China mirrors when enabled."""
    if device == "cpu":
        flavors = ("cpu",)
    elif device == "cu124":
        flavors = ("cu124", "cu126")
    else:
        flavors = ("cu126", "cu124")

    candidates: list[PyTorchMirror] = []
    if mirror == "tuna":
        for flv in flavors:
            candidates.extend(
                [
                    PyTorchMirror(
                        url=f"https://mirror.sjtu.edu.cn/pytorch-wheels/{flv}/",
                        label=f"上海交大镜像 ({flv})",
                        flavor=flv,
                        domestic=True,
                        needs_extra_pypi=False,
                    ),
                    PyTorchMirror(
                        url=f"https://mirror.nju.edu.cn/pytorch/whl/{flv}/",
                        label=f"南京大学镜像 ({flv})",
                        flavor=flv,
                        domestic=True,
                        needs_extra_pypi=False,
                    ),
                ]
            )
    for flv in flavors:
        candidates.append(
            PyTorchMirror(
                url=f"https://download.pytorch.org/whl/{flv}",
                label=f"PyTorch 官方源 ({flv})",
                flavor=flv,
                domestic=False,
                needs_extra_pypi=False,
            )
        )
    return candidates


def _extract_latest_wheel_version(html: str, pkg: str, flavor: str, py_tag: str, plat_tag: str) -> str:
    """Extract highest PEP 440 version string (e.g. '2.7.1+cu126') from a PEP 503 index page."""
    decoded = unquote(html)
    pat = re.compile(
        rf"{re.escape(pkg)}-(\d+\.\d+\.\d+)\+{re.escape(flavor)}-{re.escape(py_tag)}-{re.escape(py_tag)}-{re.escape(plat_tag)}[^\s\"'<>]*\.whl",
        re.IGNORECASE,
    )
    best_tuple: tuple[int, ...] = ()
    best_ver = ""
    for m in pat.finditer(decoded):
        ver_core = m.group(1)
        tup = tuple(int(part) for part in ver_core.split("."))
        if tup > best_tuple:
            best_tuple = tup
            best_ver = f"{ver_core}+{flavor}"
    return best_ver


def _fetch_index_html(url: str, timeout: float = 4.0) -> str:
    req = Request(url, headers={"User-Agent": "pip/25.0"})
    with urlopen(req, timeout=timeout) as resp:
        if getattr(resp, "status", 200) != 200:
            return ""
        return resp.read(8 * 1024 * 1024).decode("utf-8", errors="ignore")


def probe_pytorch_mirror(
    cand: PyTorchMirror,
    with_vlm: bool = False,
    py_tag: str | None = None,
    plat_tag: str | None = None,
    timeout: float = 4.0,
) -> tuple[bool, str, str]:
    """Lightweight pre-flight check verifying index reachability and wheel availability.

    Returns ``(ok, latest_torch_ver, latest_torchvision_ver)``.
    """
    tag_py = py_tag or f"cp{sys.version_info.major}{sys.version_info.minor}"
    tag_plat = plat_tag or ("win_amd64" if sys.platform == "win32" else "manylinux")
    base = cand.url.rstrip("/")
    try:
        torch_html = _fetch_index_html(f"{base}/torch/", timeout=timeout)
    except Exception:
        return False, "", ""
    if not torch_html:
        return False, "", ""
    torch_ver = _extract_latest_wheel_version(torch_html, "torch", cand.flavor, tag_py, tag_plat)
    if not torch_ver:
        return False, "", ""
    tv_ver = ""
    if with_vlm:
        try:
            tv_html = _fetch_index_html(f"{base}/torchvision/", timeout=timeout)
            tv_ver = _extract_latest_wheel_version(tv_html, "torchvision", cand.flavor, tag_py, tag_plat)
        except Exception:
            return False, "", ""
        if not tv_ver:
            return False, "", ""
    return True, torch_ver, tv_ver


def _run(cmd: list[str], title: str) -> None:
    print(f"\n==> {title}", flush=True)
    print("    " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def _run_pip_with_fallback(py: Path, args: list[str], title: str, mirror: str) -> None:
    """Run pip install preferring configured mirror, falling back to official PyPI on error."""
    if mirror == "tuna":
        try:
            _run([str(py), "-m", "pip", *args, "-i", TUNA_INDEX], f"{title} (清华镜像)")
            return
        except subprocess.CalledProcessError:
            print(f"[WARN] 清华镜像安装失败，自动回退官方 PyPI 重试：{title}", flush=True)
    _run([str(py), "-m", "pip", *args], title)


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _site_packages_dirs(venv_dir: Path) -> list[Path]:
    if sys.platform == "win32":
        return [venv_dir / "Lib" / "site-packages"]
    return sorted(venv_dir.glob("lib/python*/site-packages"))


def _has_package_dir(venv_dir: Path, pkg_name: str) -> bool:
    for sp in _site_packages_dirs(venv_dir):
        if (sp / pkg_name).is_dir() or (sp / f"{pkg_name}.py").is_file():
            return True
    return False


def is_main_venv_ready(venv_dir: Path) -> bool:
    return _venv_python(venv_dir).is_file() and _has_package_dir(venv_dir, "PySide6") and _has_package_dir(
        venv_dir, "paddleocr"
    )


def is_tts_venv_ready(venv_dir: Path, require_vlm: bool = False) -> bool:
    base_ok = (
        _venv_python(venv_dir).is_file()
        and _has_package_dir(venv_dir, "kokoro")
        and _has_package_dir(venv_dir, "fastapi")
        and _has_package_dir(venv_dir, "uvicorn")
        and _has_package_dir(venv_dir, "torch")
    )
    if not base_ok:
        return False
    if require_vlm:
        return (
            _has_package_dir(venv_dir, "transformers")
            and _has_package_dir(venv_dir, "torchvision")
            and _has_package_dir(venv_dir, "PIL")
        )
    return True


def detect_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU is accessible via nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def detect_local_vlm_model(root: Path | None = None) -> Path | None:
    """Detect whether InternVL2.5-1B weights exist under portable model directories."""
    wb = Path(root) if root is not None else ROOT
    env_root = os.environ.get("PRTS_MODELS_ROOT", "").strip()
    roots: list[Path] = []
    if env_root:
        roots.append(Path(env_root))
    roots.extend([wb / "models", wb / "模型", wb.parent / "模型", wb.parent / "models"])
    rel_candidates = (
        Path("InternVL2.5-1B"),
        Path("vlm") / "InternVL2.5-1B",
        Path("视觉模型") / "InternVL2.5 1B",
        Path("InternVL2.5 1B"),
    )
    for base in roots:
        for rel in rel_candidates:
            cand = base / rel
            if cand.is_dir() and (cand / "config.json").is_file():
                return cand
    return None


def resolve_auto_plan(root: Path | None = None) -> tuple[str, str, bool]:
    """Compute unattended first-run deployment settings: (device, mirror, with_vlm)."""
    device = "cu126" if detect_nvidia_gpu() else "cpu"
    mirror = "tuna"
    with_vlm = detect_local_vlm_model(root) is not None
    return device, mirror, with_vlm


def _ensure_venv(venv_dir: Path) -> Path:
    py = _venv_python(venv_dir)
    if not py.is_file():
        _run([sys.executable, "-m", "venv", str(venv_dir)], f"Creating virtual environment: {venv_dir.name}")
    else:
        print(f"[OK] Reusing existing environment: {venv_dir.name}", flush=True)
    return py


def _install_pytorch(py_tts: Path, device: str, with_vlm: bool, mirror: str = "tuna") -> None:
    pkgs = ["torch", "torchvision"] if with_vlm else ["torch"]
    candidates = pytorch_index_candidates(device=device, mirror=mirror)
    base_flags = ["--retries", "5", "--timeout", "60"]

    def _build_attempts(cand: PyTorchMirror, torch_ver: str, tv_ver: str) -> list[tuple[list[str], str]]:
        attempts: list[tuple[list[str], str]] = []
        if cand.needs_extra_pypi and torch_ver:
            # Pin exact +cu126/+cu124/+cpu version so extra PyPI mirror only supplies small pure-Python deps
            pinned_pkgs = [f"torch=={torch_ver}"]
            if with_vlm:
                pinned_pkgs.append(f"torchvision=={tv_ver}" if tv_ver else "torchvision")
            attempts.append(
                (
                    [
                        str(py_tts),
                        "-m",
                        "pip",
                        "install",
                        *base_flags,
                        *pinned_pkgs,
                        "--index-url",
                        cand.url,
                        "--extra-index-url",
                        TUNA_INDEX,
                    ],
                    f"Installing {' + '.join(pkgs)} via {cand.label}",
                )
            )
        attempts.append(
            (
                [str(py_tts), "-m", "pip", "install", *base_flags, *pkgs, "--index-url", cand.url],
                f"Installing {' + '.join(pkgs)} via {cand.label}",
            )
        )
        if cand.domestic and not cand.needs_extra_pypi:
            pinned_pkgs = [f"torch=={torch_ver}"] if torch_ver else ["torch"]
            if with_vlm:
                pinned_pkgs.append(f"torchvision=={tv_ver}" if tv_ver else "torchvision")
            attempts.append(
                (
                    [
                        str(py_tts),
                        "-m",
                        "pip",
                        "install",
                        *base_flags,
                        *pinned_pkgs,
                        "--index-url",
                        cand.url,
                        "--extra-index-url",
                        TUNA_INDEX,
                    ],
                    f"Installing {' + '.join(pkgs)} via {cand.label} (+清华依赖源)",
                )
            )
        return attempts

    if mirror == "tuna":
        size_note = "（CUDA 版约 2.6 GB，国内镜像约需 1~5 分钟，请耐心等待）" if device != "cpu" else "（CPU 版约 200 MB）"
        print(f"\n==> 优先使用国内镜像源安装 PyTorch ({device}) {size_note}...", flush=True)

    last_err: Exception | None = None
    any_domestic_probed_ok = False
    skipped_domestic: list[PyTorchMirror] = []

    for cand in candidates:
        torch_ver = ""
        tv_ver = ""
        if cand.domestic and mirror == "tuna":
            ok, torch_ver, tv_ver = probe_pytorch_mirror(cand, with_vlm=with_vlm)
            if not ok:
                print(f"    [跳过] {cand.label}（暂不可达或未同步当前 Python 版本）", flush=True)
                skipped_domestic.append(cand)
                continue
            any_domestic_probed_ok = True
            print(f"    [命中国内源] {cand.label} -> {torch_ver}", flush=True)
        elif not cand.domestic and mirror == "tuna" and not any_domestic_probed_ok and skipped_domestic:
            # Safety net: if all urllib pre-flight probes failed (e.g. proxy only configured for pip),
            # try domestic mirrors directly with pip before falling back to overseas official CDN.
            print("[WARN] 国内镜像预检均未命中，尝试直接通过 pip 连接国内镜像...", flush=True)
            for fallback_dom in skipped_domestic:
                for cmd, title in _build_attempts(fallback_dom, "", ""):
                    try:
                        _run(cmd, title)
                        return
                    except subprocess.CalledProcessError as exc:
                        last_err = exc
                        print(f"[WARN] {title} 失败，自动尝试下一镜像...", flush=True)
            skipped_domestic.clear()

        for cmd, title in _build_attempts(cand, torch_ver, tv_ver):
            try:
                _run(cmd, title)
                return
            except subprocess.CalledProcessError as exc:
                last_err = exc
                print(f"[WARN] {title} 失败，自动尝试下一镜像...", flush=True)

    if last_err is not None:
        raise last_err


def detect_local_kokoro_model(root: Path | None = None) -> Path | None:
    """Detect whether local Kokoro-82M weights + config + voices exist under portable model directories."""
    wb = Path(root) if root is not None else ROOT
    env_root = os.environ.get("PRTS_MODELS_ROOT", "").strip()
    roots: list[Path] = []
    if env_root:
        roots.append(Path(env_root))
    roots.extend([wb / "models", wb / "模型", wb.parent / "模型", wb.parent / "models"])
    rel_candidates = (
        Path("Kokoro-82M"),
        Path("语音模型") / "Kokoro-82M",
        Path("tts") / "Kokoro-82M",
        Path("kokoro-82m"),
    )
    for base in roots:
        for rel in rel_candidates:
            cand = base / rel
            voices_dir = cand / "voices"
            if (
                (cand / "kokoro-v1_1-zh.pth").is_file()
                and (cand / "config.json").is_file()
                and voices_dir.is_dir()
                and any(voices_dir.glob("*.pt"))
            ):
                return cand
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _list_kokoro_voice_paths(timeout: float = 15.0) -> list[str]:
    """Fetch remote voices/*.pt relative paths from ModelScope, falling back to HF-mirror."""
    try:
        raw = _fetch_index_html(KOKORO_MODELSCOPE_FILES_API, timeout=timeout)
        data = json.loads(raw)
        files = data.get("Data", {}).get("Files", [])
        voices = sorted(
            str(item.get("Path", ""))
            for item in files
            if str(item.get("Path", "")).startswith("voices/") and str(item.get("Path", "")).endswith(".pt")
        )
        if voices:
            return voices
    except Exception:
        pass

    raw = _fetch_index_html(KOKORO_HFMIRROR_VOICES_API, timeout=timeout)
    items = json.loads(raw)
    voices = sorted(
        str(item.get("path", ""))
        for item in items
        if str(item.get("path", "")).startswith("voices/") and str(item.get("path", "")).endswith(".pt")
    )
    if not voices:
        raise RuntimeError("未能从 ModelScope 或 HF-mirror 获取 Kokoro-82M 音色文件列表")
    return voices


def _download_file_atomic(
    urls: list[str],
    dest: Path,
    expected_sha256: str = "",
    show_progress: bool = False,
    timeout: float = 60.0,
) -> None:
    """Download a single file atomically via .part temp file with mirror failover and optional SHA256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if not expected_sha256 or _sha256_file(dest) == expected_sha256.lower():
            return

    part = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for url in urls:
        try:
            req = Request(url, headers={"User-Agent": "PRTS-Voice-Setup/0.1"})
            with urlopen(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) != 200:
                    raise RuntimeError(f"HTTP {getattr(resp, 'status', 0)}")
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                next_pct = 10
                t0 = time.perf_counter()
                h = hashlib.sha256() if expected_sha256 else None
                with part.open("wb") as fh:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        if h is not None:
                            h.update(chunk)
                        done += len(chunk)
                        if show_progress and total > 0:
                            pct = int(done * 100 / total)
                            if pct >= next_pct:
                                dt = max(time.perf_counter() - t0, 1e-6)
                                mbps = (done / (1024 * 1024)) / dt
                                print(
                                    f"    {dest.name}: {done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB "
                                    f"({pct}%) · {mbps:.1f} MB/s",
                                    flush=True,
                                )
                                next_pct = ((pct // 10) + 1) * 10
            if expected_sha256 and h is not None:
                digest = h.hexdigest().lower()
                if digest != expected_sha256.lower():
                    raise RuntimeError(f"SHA256 校验失败: got {digest[:12]} expected {expected_sha256[:12]}")
            part.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            try:
                part.unlink(missing_ok=True)
            except Exception:
                pass
            if show_progress:
                print(f"    [WARN] 下载失败 ({url[:56]}...): {exc}，尝试备用镜像...", flush=True)
    if last_err is not None:
        raise last_err


def download_kokoro_model(target_dir: Path, mirror: str = "tuna") -> Path:
    """Download open-source Kokoro-82M v1.1-zh weights & voices from ModelScope / HF-mirror."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    bases = (
        [KOKORO_MODELSCOPE_BASE, KOKORO_HFMIRROR_BASE]
        if mirror == "tuna"
        else [KOKORO_HFMIRROR_BASE, KOKORO_MODELSCOPE_BASE]
    )

    def _urls_for(rel_path: str) -> list[str]:
        enc = quote(rel_path, safe="/")
        return [f"{b}/{enc}" for b in bases]

    print(f"\n==> 正在下载开源 L1 语音模型 Kokoro-82M v1.1-zh (Apache-2.0) 至: {target_dir}", flush=True)
    _download_file_atomic(_urls_for("config.json"), target_dir / "config.json", show_progress=False)
    try:
        _download_file_atomic(_urls_for("README.md"), target_dir / "README.md", show_progress=False)
    except Exception:
        pass
    _download_file_atomic(
        _urls_for("kokoro-v1_1-zh.pth"),
        target_dir / "kokoro-v1_1-zh.pth",
        expected_sha256=KOKORO_WEIGHT_SHA256,
        show_progress=True,
        timeout=120.0,
    )

    voice_paths = _list_kokoro_voice_paths()
    print(f"    正在并发下载 {len(voice_paths)} 个中文音色包 (voices/*.pt)...", flush=True)
    pending = [rel for rel in voice_paths if not (target_dir / rel).is_file() or (target_dir / rel).stat().st_size == 0]
    done_cnt = len(voice_paths) - len(pending)
    if pending:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(_download_file_atomic, _urls_for(rel), target_dir / rel, "", False, 45.0): rel
                for rel in pending
            }
            for fut in as_completed(futs):
                fut.result()
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(voice_paths):
                    print(f"    音色包进度: {done_cnt} / {len(voice_paths)}", flush=True)

    print(f"[OK] Kokoro-82M 模型已就绪: {target_dir}", flush=True)
    return target_dir


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
        print(
            f"[ERROR] Requires Python 3.10 ~ 3.12 (current: {sys.version.split()[0]}).",
            file=sys.stderr,
        )
        return 1

    parser = argparse.ArgumentParser(description="Setup isolated .venv-main and .venv-tts for PRTS Voice Companion.")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="First-run deployment: auto-detect NVIDIA GPU, local VLM weights, and use China mirror with fallback.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-installing packages even when .venv-main / .venv-tts already look ready.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cu126", "cu124", "cpu"),
        default="auto",
        help="PyTorch flavor for .venv-tts (default: auto).",
    )
    parser.add_argument(
        "--mirror",
        choices=("auto", "default", "tuna"),
        default="auto",
        help="Optional PyPI mirror (tuna = Tsinghua mirror).",
    )
    parser.add_argument(
        "--with-vlm",
        action="store_true",
        help="Also install transformers/timm/einops/accelerate/torchvision/Pillow in .venv-tts for InternVL2.5-1B.",
    )
    kokoro_group = parser.add_mutually_exclusive_group()
    kokoro_group.add_argument(
        "--download-kokoro",
        action="store_true",
        help="Download open-source L1 Kokoro-82M v1.1-zh weights (~363 MB) if missing.",
    )
    kokoro_group.add_argument(
        "--no-download-kokoro",
        action="store_true",
        help="Skip prompting/downloading local Kokoro-82M weights.",
    )
    args = parser.parse_args(argv)

    auto_device, auto_mirror, auto_vlm = resolve_auto_plan(ROOT)
    kokoro_found = detect_local_kokoro_model(ROOT)
    device = args.device
    mirror = args.mirror
    with_vlm = args.with_vlm

    if args.auto:
        device = auto_device if device == "auto" else device
        mirror = auto_mirror if mirror == "auto" else mirror
        with_vlm = with_vlm or auto_vlm
        accel_desc = f"NVIDIA 显卡加速 ({device})" if device != "cpu" else "纯 CPU 运行"
        vlm_desc = "已检测到视觉模型，自动安装看图辨性别组件" if with_vlm else "未放置视觉模型，跳过（不影响正常配音）"
        print(
            f"[自动部署] 检测方案: {accel_desc} | 下载源={'国内高速镜像' if mirror == 'tuna' else '官方源'} | 未知角色看图辨性别={vlm_desc}",
            flush=True,
        )
    elif device == "auto":
        if sys.stdin.isatty():
            gpu_hint = "检测到 NVIDIA 显卡，推荐 1" if auto_device != "cpu" else "未检测到 NVIDIA 显卡，推荐 2"
            print("\n[1/4] 语音生成加速方式（直接回车将采用推荐项）", flush=True)
            print("  - 选 1（NVIDIA 显卡加速）：配音速度更快，首次需下载约 2.6 GB 显卡加速组件", flush=True)
            print("  - 选 2（纯 CPU 运行）：无需独立显卡，仅下载约 200 MB，配音稍慢但可正常使用", flush=True)
            ans = input(f"请选择 [1=NVIDIA 显卡加速 / 2=纯 CPU，{gpu_hint}]: ").strip()
            if ans == "1":
                device = "cu126"
            elif ans == "2":
                device = "cpu"
            else:
                device = auto_device
            if mirror == "auto":
                print("\n[2/4] 国内高速镜像加速", flush=True)
                print("  - 选 Y（推荐）：使用国内高校镜像站高速下载，国内网络无需代理", flush=True)
                print("  - 选 N：使用海外官方源（国内直连可能较慢）", flush=True)
                ans_m = input("是否使用国内镜像源加速下载? [Y/n]: ").strip().lower()
                mirror = "default" if ans_m in ("n", "no") else "tuna"
            if not with_vlm:
                vlm_default = "Y/n" if auto_vlm else "y/N"
                print("\n[3/4] 未知角色“看图辨性别”扩展（可选，对应 InternVL2.5-1B 视觉模型）", flush=True)
                print("  - 作用：遇到剧情里没录入过性别的陌生路人 / NPC 时，让 AI 看一眼立绘自动判断男女，", flush=True)
                print("          防止出现“大汉配女声 / 少女配粗犷男声”的违和感。", flush=True)
                print("  - 怎么选：不装完全不影响正常使用（已知干员自带性别库，软件内也能随时一键改男女）；", flush=True)
                print("            如果你下的是含完整模型的云盘整合包建议选 Y，精简版未放视觉模型直接选 N 即可。", flush=True)
                ans_v = input(f"是否安装“看图辨性别”扩展依赖? [{vlm_default}]: ").strip().lower()
                if ans_v in ("y", "yes"):
                    with_vlm = True
                elif ans_v in ("n", "no"):
                    with_vlm = False
                else:
                    with_vlm = auto_vlm
        else:
            device = auto_device
            mirror = auto_mirror if mirror == "auto" else mirror
            with_vlm = with_vlm or auto_vlm
    else:
        mirror = "default" if mirror == "auto" else mirror

    # Ask up-front whether to also download open-source L1 Kokoro-82M when missing locally
    download_kokoro = False
    if kokoro_found is not None:
        print(f"[OK] 已检测到免费本地离线配音模型 (Kokoro-82M): {kokoro_found}", flush=True)
    elif args.download_kokoro:
        download_kokoro = True
    elif args.no_download_kokoro:
        download_kokoro = False
    elif sys.stdin.isatty():
        step_tag = "[可选下载]" if args.auto else "[4/4]"
        print(f"\n{step_tag} 免费本地离线配音模型（Kokoro-82M，约 363 MB，开源免费）", flush=True)
        print("  - 作用：装好后无需联网、无需买任何云端 API 额度，软件自带 100+ 中文声线，直接就能给剧情离线配音。", flush=True)
        print("  - 怎么选：打算免费离线使用强烈建议选 Y 一键顺手下载；", flush=True)
        print("            如果你只打算在软件里接自己的云端付费语音（如 MiniMax / 阿里百炼 / 豆包等），可选 N 跳过。", flush=True)
        ans_k = input("未检测到本地免费配音模型，是否顺手从国内 ModelScope 镜像一键下载? [Y/n]: ").strip().lower()
        download_kokoro = ans_k not in ("n", "no")

    main_venv = ROOT / ".venv-main"
    tts_venv = ROOT / ".venv-tts"
    need_env_install = (
        args.force
        or not is_main_venv_ready(main_venv)
        or not is_tts_venv_ready(tts_venv, require_vlm=with_vlm)
    )
    if need_env_install:
        print(
            "[提醒] 即将下载并部署 Python 依赖（含 .dll/.exe）。若安装了 360/火绒等杀软，建议先临时关闭或将本目录加入信任区以防误拦。",
            flush=True,
        )

    # 1. Main UI + PaddleOCR environment (.venv-main) — MUST stay isolated from PyTorch
    if not args.force and is_main_venv_ready(main_venv):
        print("[OK] .venv-main 已就绪，跳过重复安装（如需重装请加 --force）。", flush=True)
    else:
        py_main = _ensure_venv(main_venv)
        _run_pip_with_fallback(py_main, ["install", "--upgrade", "pip"], "Upgrading pip in .venv-main", mirror)
        _run_pip_with_fallback(py_main, ["install", "-e", ".[main]"], "Installing [main] deps in .venv-main", mirror)

    # 2. Isolated TTS backend environment (.venv-tts)
    if not args.force and is_tts_venv_ready(tts_venv, require_vlm=with_vlm):
        print("[OK] .venv-tts 已就绪，跳过重复安装（如需重装请加 --force）。", flush=True)
    else:
        py_tts = _ensure_venv(tts_venv)
        _run_pip_with_fallback(py_tts, ["install", "--upgrade", "pip"], "Upgrading pip in .venv-tts", mirror)
        _install_pytorch(py_tts, device=device, with_vlm=with_vlm, mirror=mirror)
        _run_pip_with_fallback(py_tts, ["install", "-e", ".[tts]"], "Installing [tts] deps in .venv-tts", mirror)
        if with_vlm:
            _run_pip_with_fallback(
                py_tts,
                ["install", "transformers", "timm", "einops", "accelerate", "Pillow"],
                "Installing optional InternVL2.5-1B VLM dependencies in .venv-tts",
                mirror,
            )

    # Resolve target models root without creating an empty ./models that shadows ../模型
    env_models = os.environ.get("PRTS_MODELS_ROOT", "").strip()
    existing_models = [p for p in (ROOT / "models", ROOT / "模型", ROOT.parent / "模型", ROOT.parent / "models") if p.is_dir()]
    if env_models:
        models_root = Path(env_models)
    elif existing_models:
        models_root = existing_models[0]
    else:
        models_root = ROOT / "models"
        models_root.mkdir(exist_ok=True)

    # 3. Optional open-source L1 Kokoro-82M download
    if download_kokoro:
        try:
            download_kokoro_model(models_root / "Kokoro-82M", mirror=mirror)
        except Exception as exc:
            print(
                f"\n[WARN] 自动下载 Kokoro-82M 模型失败: {exc}\n"
                "       不影响程序启动；您可稍后重新运行「安装运行环境.bat」重试，或前往设置页使用 L3 云端 TTS。",
                flush=True,
            )

    print("\n============================================================", flush=True)
    print("环境部署完成！", flush=True)
    print(f"1. 模型目录: {models_root}", flush=True)
    print("2. 日常直接双击「启动PRTS语音伴随引擎.bat」即可无黑框秒启。", flush=True)
    print("3. 如需桌面图标，可双击「创建桌面快捷方式.bat」。", flush=True)
    print("============================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
