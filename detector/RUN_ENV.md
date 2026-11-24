# Run environment

Update when the machine, model or server setup changes. Every results row also records the model file,
build, context and sampling settings.

| Field | Value |
|---|---|
| Machine / GPU | NVIDIA GeForce RTX 4080 (16 GB), 32 GB RAM, all layers on GPU (`-ngl 99`) |
| OS | Windows 11 |
| Python | 3.13 (stdlib only for `detector/`; the data pipeline needs pandas, pyarrow, huggingface_hub) |
| llama.cpp build | b12242 (commit 3b4d6ab3f) |
| Model | `gpt-oss-20b-MXFP4.gguf`, SHA256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901` |
| Context | 65536, one slot (`-np 1`) |
| Server sampling | temperature 1.0, top-p 1.0 (OpenAI's recommended gpt-oss settings); a run can override temperature per request |
| Reasoning effort | per run (`--think`), sent as `chat_template_kwargs.reasoning_effort` |
| AIDev revision | `v4` (pinned in `data_pipeline/common.py`) |

Server command:

```powershell
llama-server.exe -m gpt-oss-20b-MXFP4.gguf -c 65536 -np 1 -ngl 99 --jinja --temp 1.0 --top-p 1.0 --port 8080
```

Notes:
- One hard system freeze (no blue screen, no driver error) happened on 2026-11-13 during a ~48K-token
  prompt; the same prompt ran fine afterwards. Runs are crash-safe (see README), so just resume.
- Measured on the 50-PR pilot: median 4.3 s/PR, max 18 s.
