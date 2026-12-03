# Testing and Validation

Use the repository's existing virtual environment for local Python work. CI workflows are authoritative for isolated dependencies and pinned versions because this repository has no root Python project manifest.

## Python

本機與 CI 使用 uv 0.13.12。以獨立安裝方式安裝的 uv 可用
`uv self update` 更新；CI 版本固定在 workflow 中，以保持可重現性。

型別檢查使用 ty 1.0.0：

```sh
uv venv .venv-typecheck --python 3.11
uv pip install --python .venv-typecheck/bin/python \
  -r requirements-typecheck.txt --index-strategy unsafe-best-match
.venv-typecheck/bin/ty check --python .venv-typecheck
```

檢查涵蓋所有 Python 元件及測試：operator、sim、services、eval、gui、
scripts、tests 與 docker。根目錄 `ty.toml` 設定來源與匯入路徑；
CI 會因型別錯誤而失敗，沒有 baseline 或整類診斷忽略規則。
`requirements-typecheck.txt` 提供獨立的 Python 3.11 CPU 檢查環境，
不需 GPU、CUDA，也不會更新 `.venv-m11`。
額外的套件索引僅用來取得官方 PyTorch CPU wheel。

環境建立後，重複執行最後一行即可。明確指定 `--python`，
避免 ty 誤用本機訓練環境或 uv 工具隔離環境的套件搜尋路徑。

```bash
PYTHONPATH=. .venv-m11/bin/python -m pytest sim/tests/ -q
PYTHONPATH=. .venv-m11/bin/python -m pytest services/rl_scheduler/tests/ -q
PYTHONPATH=operator .venv-m11/bin/python -m pytest operator/tests/ -q
```

The RL scheduler tests require PyTorch. CI installs a CPU-only build; local training may use the CUDA-enabled `.venv-m11` environment.

## Lua and Helm

```bash
luajit tests/lua/rl_hook_test.lua
luajit tests/lua/submit_helper_test.lua
helm lint chart/
helm unittest chart/
```

`helm unittest` requires the `helm-unittest` plugin. See `.github/workflows/` for the pinned CI versions and complete test matrix. `scripts/verify-live.sh` is an integration check against a running GPU cluster, not a local unit test.
