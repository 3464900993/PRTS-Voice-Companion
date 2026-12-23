"""Tests for first-run automatic dual-venv deployment script and Windows launcher."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys


def _load_setup_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "setup_envs.py"
    spec = importlib.util.spec_from_file_location("prts_setup_envs", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prts_setup_envs"] = mod
    spec.loader.exec_module(mod)
    return mod


def _touch_venv(venv_dir: Path, pkgs: tuple[str, ...]) -> Path:
    if sys.platform == "win32":
        py = venv_dir / "Scripts" / "python.exe"
        sp = venv_dir / "Lib" / "site-packages"
    else:
        py = venv_dir / "bin" / "python"
        sp = venv_dir / "lib" / "python3.12" / "site-packages"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    for pkg in pkgs:
        (sp / pkg).mkdir(parents=True, exist_ok=True)
    return py


def test_venv_readiness_and_vlm_detection(tmp_path: Path, monkeypatch) -> None:
    mod = _load_setup_module()
    monkeypatch.delenv("PRTS_MODELS_ROOT", raising=False)

    wb = tmp_path / "wb"
    wb.mkdir()
    assert mod.detect_local_vlm_model(wb) is None

    vlm_dir = wb / "models" / "InternVL2.5-1B"
    vlm_dir.mkdir(parents=True)
    (vlm_dir / "config.json").write_text("{}", encoding="utf-8")
    assert mod.detect_local_vlm_model(wb) == vlm_dir

    main_venv = wb / ".venv-main"
    assert not mod.is_main_venv_ready(main_venv)
    _touch_venv(main_venv, ("PySide6",))
    assert not mod.is_main_venv_ready(main_venv)
    _touch_venv(main_venv, ("PySide6", "paddleocr"))
    assert mod.is_main_venv_ready(main_venv)

    tts_venv = wb / ".venv-tts"
    _touch_venv(tts_venv, ("kokoro", "fastapi", "uvicorn", "torch"))
    assert mod.is_tts_venv_ready(tts_venv, require_vlm=False)
    assert not mod.is_tts_venv_ready(tts_venv, require_vlm=True)

    # Missing Pillow or torchvision must still fail require_vlm=True
    _touch_venv(tts_venv, ("transformers",))
    assert not mod.is_tts_venv_ready(tts_venv, require_vlm=True)
    _touch_venv(tts_venv, ("torchvision", "PIL"))
    assert mod.is_tts_venv_ready(tts_venv, require_vlm=True)


def test_auto_deploy_installs_vlm_deps_falls_back_mirror_and_skips_ready_main(tmp_path: Path, monkeypatch) -> None:
    mod = _load_setup_module()
    monkeypatch.delenv("PRTS_MODELS_ROOT", raising=False)

    wb = tmp_path / "wb"
    (wb / "models" / "InternVL2.5-1B").mkdir(parents=True)
    (wb / "models" / "InternVL2.5-1B" / "config.json").write_text("{}", encoding="utf-8")
    # Pre-populate .venv-main as already complete (simulates resume after interrupted setup)
    _touch_venv(wb / ".venv-main", ("PySide6", "paddleocr"))

    monkeypatch.setattr(mod, "ROOT", wb)
    monkeypatch.setattr(mod, "detect_nvidia_gpu", lambda: True)
    monkeypatch.setattr(
        mod,
        "probe_pytorch_mirror",
        lambda cand, with_vlm=False, **kw: (
            ("mirror.nju.edu.cn" in cand.url and cand.flavor == "cu126"),
            "2.7.1+cu126" if ("mirror.nju.edu.cn" in cand.url and cand.flavor == "cu126") else "",
            "0.22.1+cu126" if ("mirror.nju.edu.cn" in cand.url and cand.flavor == "cu126" and with_vlm) else "",
        ),
    )

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], title: str) -> None:
        calls.append(list(cmd))
        # Simulate venv creation
        if len(cmd) >= 4 and cmd[1:3] == ["-m", "venv"]:
            _touch_venv(Path(cmd[3]), ())
            return
        # Simulate Tsinghua mirror failure on .[tts] to verify official PyPI fallback
        if ".[tts]" in cmd and mod.TUNA_INDEX in cmd:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(mod, "_run", fake_run)

    rc = mod.main(["--auto"])
    assert rc == 0

    # .venv-main was already ready -> must NOT be re-installed
    assert not any(".[main]" in c for c in calls)

    # .venv-tts skipped dead Aliyun probe and installed torch + torchvision from domestic NJU cu126 mirror
    torch_cmds = [c for c in calls if any(x.startswith("torch") for x in c) and "--index-url" in c]
    assert len(torch_cmds) == 1
    assert any(x.startswith("torchvision") for x in torch_cmds[0])
    assert "https://mirror.nju.edu.cn/pytorch/whl/cu126/" in torch_cmds[0]

    # .[tts] failed on tuna and automatically retried on official PyPI
    tts_cmds = [c for c in calls if ".[tts]" in c]
    assert len(tts_cmds) == 2
    assert mod.TUNA_INDEX in tts_cmds[0]
    assert mod.TUNA_INDEX not in tts_cmds[1]

    # VLM packages must include Pillow alongside transformers/timm/einops/accelerate
    vlm_cmds = [c for c in calls if "transformers" in c]
    assert len(vlm_cmds) == 1
    for pkg in ("transformers", "timm", "einops", "accelerate", "Pillow"):
        assert pkg in vlm_cmds[0]


def test_pytorch_domestic_mirror_order_probe_and_failover(tmp_path: Path, monkeypatch) -> None:
    mod = _load_setup_module()

    # Domestic candidates must precede overseas official fallback for both cu126 and cu124
    cands = mod.pytorch_index_candidates("cu126", mirror="tuna")
    assert cands[0].domestic and "mirror.sjtu.edu.cn" in cands[0].url and cands[0].flavor == "cu126"
    assert cands[1].domestic and "mirror.nju.edu.cn" in cands[1].url and cands[1].flavor == "cu126"
    assert cands[2].domestic and "mirror.sjtu.edu.cn" in cands[2].url and cands[2].flavor == "cu124"
    assert cands[3].domestic and "mirror.nju.edu.cn" in cands[3].url and cands[3].flavor == "cu124"
    assert not cands[-1].domestic and "download.pytorch.org" in cands[-1].url

    # Default mirror should only include official PyTorch indices
    official_cands = mod.pytorch_index_candidates("cpu", mirror="default")
    assert len(official_cands) == 1 and "download.pytorch.org/whl/cpu" in official_cands[0].url

    # PEP 503 wheel version parser must pick the highest matching wheel for current py_tag
    sample_html = (
        '<a href="torch-2.6.0%2Bcu126-cp312-cp312-win_amd64.whl">a</a>'
        '<a href="torch-2.10.1%2Bcu126-cp312-cp312-win_amd64.whl">b</a>'
        '<a href="torch-2.12.0%2Bcu126-cp311-cp311-win_amd64.whl">c</a>'
    )
    assert mod._extract_latest_wheel_version(sample_html, "torch", "cu126", "cp312", "win_amd64") == "2.10.1+cu126"

    # Simulate SJTU passing probe, failing pip, and failing over cleanly to NJU
    monkeypatch.setattr(
        mod,
        "probe_pytorch_mirror",
        lambda cand, with_vlm=False, **kw: (True, f"2.14.1+{cand.flavor}", f"0.29.1+{cand.flavor}"),
    )
    attempted_urls: list[str] = []

    def fake_run_failover(cmd: list[str], title: str) -> None:
        idx = cmd[cmd.index("--index-url") + 1]
        attempted_urls.append(idx)
        if "mirror.sjtu.edu.cn" in idx:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(mod, "_run", fake_run_failover)
    mod._install_pytorch(tmp_path / "python.exe", device="cu126", with_vlm=True, mirror="tuna")
    assert any("mirror.sjtu.edu.cn/pytorch-wheels/cu126/" in u for u in attempted_urls)
    assert attempted_urls[-1] == "https://mirror.nju.edu.cn/pytorch/whl/cu126/"


def test_kokoro_download_prompt_atomic_failover_and_missing_l1_guard(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import io
    import json
    from arknights_voice.shared.config import AppConfig
    from arknights_voice.ui.backend_launcher import LocalTtsBackendSupervisor

    mod = _load_setup_module()
    monkeypatch.delenv("PRTS_MODELS_ROOT", raising=False)

    # 1. Standard open-source path comes first when models/ is empty
    wb = tmp_path / "wb"
    (wb / "models").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(wb / "data"), models_root=str(wb / "models"))
    assert cfg.kokoro_dir == wb / "models" / "Kokoro-82M"
    assert cfg.paddle_det_dir == wb / "models" / "paddleocr" / "det"
    assert cfg.paddle_rec_dir == wb / "models" / "paddleocr" / "rec"
    assert cfg.vlm_dir == wb / "models" / "InternVL2.5-1B"

    # 2. Supervisor refuses to spawn doomed subprocess when Kokoro weights are absent
    sup = LocalTtsBackendSupervisor(workbench_dir=wb, model_dir=cfg.kokoro_dir, endpoint="http://127.0.0.1:19991")
    assert not sup.is_model_ready()
    assert sup.start(wait_ready_s=0.0) is False
    assert not sup.is_running()

    # 3. download_kokoro_model supports ModelScope -> HF-mirror failover + SHA256 + voices + resume
    fake_pth = b"FAKE_KOKORO_WEIGHTS_CONTENT"
    fake_sha = hashlib.sha256(fake_pth).hexdigest()
    monkeypatch.setattr(mod, "KOKORO_WEIGHT_SHA256", fake_sha)
    monkeypatch.setattr(
        mod,
        "_fetch_index_html",
        lambda url, timeout=15.0: json.dumps(
            {
                "Data": {
                    "Files": [
                        {"Path": "config.json"},
                        {"Path": "kokoro-v1_1-zh.pth"},
                        {"Path": "voices/zf_001.pt"},
                        {"Path": "voices/zm_009.pt"},
                    ]
                }
            }
        ),
    )

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self.status = 200
            self.headers = {"Content-Length": str(len(data))}
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=60.0):
        u = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(u)
        # Force failover from ModelScope -> HF-mirror on kokoro-v1_1-zh.pth
        if "modelscope.cn" in u and u.endswith("kokoro-v1_1-zh.pth"):
            raise RuntimeError("Simulated ModelScope transient error")
        if u.endswith("kokoro-v1_1-zh.pth"):
            return _FakeResp(fake_pth)
        if u.endswith("config.json"):
            return _FakeResp(b'{"vocab": {}}')
        if u.endswith(".pt"):
            return _FakeResp(b"PT_BYTES")
        return _FakeResp(b"# Kokoro")

    monkeypatch.setattr(mod, "urlopen", fake_urlopen)
    out_dir = mod.download_kokoro_model(wb / "models" / "Kokoro-82M", mirror="tuna")
    assert mod.detect_local_kokoro_model(wb) == out_dir
    assert sup.is_model_ready()
    assert any("hf-mirror.com" in u and u.endswith("kokoro-v1_1-zh.pth") for u in seen_urls)

    # 4. Interactive setup prompts for Kokoro when missing and skips already-ready venvs
    wb2 = tmp_path / "wb2"
    wb2.mkdir()
    _touch_venv(wb2 / ".venv-main", ("PySide6", "paddleocr"))
    _touch_venv(wb2 / ".venv-tts", ("kokoro", "fastapi", "uvicorn", "torch"))
    monkeypatch.setattr(mod, "ROOT", wb2)
    monkeypatch.setattr(mod, "detect_nvidia_gpu", lambda: False)
    dl_calls: list[Path] = []
    monkeypatch.setattr(mod, "download_kokoro_model", lambda d, mirror="tuna": dl_calls.append(d) or d)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    rc = mod.main(["--auto"])
    assert rc == 0
    assert dl_calls == [wb2 / "models" / "Kokoro-82M"]

    # If user answers 'n', skip download cleanly
    dl_calls.clear()
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    rc2 = mod.main(["--auto"])
    assert rc2 == 0
    assert dl_calls == []


def test_launcher_bat_format_and_auto_deploy_hooks() -> None:
    wb = Path(__file__).resolve().parents[1]
    for name in ("启动PRTS语音伴随引擎.bat", "安装运行环境.bat", "创建桌面快捷方式.bat"):
        bat = wb / name
        raw = bat.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{name} must not have UTF-8 BOM"
        assert b"\r\n" in raw, f"{name} must use CRLF line endings"
        # Pure ASCII prevents Windows cmd.exe chcp 65001 multi-byte SetFilePointer truncation bug
        assert raw.isascii(), f"{name} body must be 100% pure ASCII to avoid cmd.exe UTF-8 seek corruption"

    for name in ("启动PRTS语音伴随引擎.bat", "安装运行环境.bat"):
        text = (wb / name).read_text(encoding="ascii")
        assert "chcp 65001" in text
        assert "scripts\\notices\\" in text
        assert "pause" in text
        assert "WindowsApps" in text

    launch_text = (wb / "启动PRTS语音伴随引擎.bat").read_text(encoding="ascii")
    assert "setup_envs.py" in launch_text and "--auto" in launch_text
    assert "PySide6" in launch_text and "kokoro" in launch_text and "torchvision" in launch_text

    notices_dir = wb / "scripts" / "notices"
    for fname in (
        "first_run_antivirus.txt",
        "setup_antivirus.txt",
        "press_any_key.txt",
        "winget_install.txt",
        "no_python.txt",
        "setup_failed.txt",
        "launch_ready.txt",
    ):
        nf = notices_dir / fname
        assert nf.is_file(), f"Missing notice file: {fname}"
        nraw = nf.read_bytes()
        assert not nraw.startswith(b"\xef\xbb\xbf")
        assert nraw.endswith(b"\r\n")
        ntxt = nraw.decode("utf-8")
        if "antivirus" in fname:
            assert "安全软件提醒" in ntxt and "360、" in ntxt and "火绒等杀毒软件误判拦截。" in ntxt
