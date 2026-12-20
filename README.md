# exo-lm

Serve one MLX model over HTTP, like `vllm serve`.

```
exo-lm mlx-community/Qwen3.6-35B-A3B-4bit --uds /tmp/qwen.sock

curl --unix-socket /tmp/qwen.sock http://x/v1/chat/completions \
  -d '{"model": "mlx-community/Qwen3.6-35B-A3B-4bit", "messages": [{"role": "user", "content": "hi"}]}'
```

The model is a directory, or a Hugging Face id already in the Hugging Face cache; nothing is
downloaded. Without `--uds` it listens on `--host`/`--port` (127.0.0.1:8000). The socket
appears once the model is ready. It speaks OpenAI (`/v1/chat/completions`, `/v1/responses`),
Claude (`/v1/messages`) and Ollama (`/ollama/api/...`).

Across machines, run the same command on each with its own `--rank`, rank 0 first. Only rank 0
serves the API.

```
# rank 0, at 10.0.0.1
exo-lm MODEL --rank 0 --uds /tmp/model.sock \
  --jaccl-devices '[[null,"rdma_en7"],["rdma_en7",null]]' --jaccl-coordinator 0.0.0.0:52600
# rank 1
exo-lm MODEL --rank 1 \
  --jaccl-devices '[[null,"rdma_en7"],["rdma_en7",null]]' --jaccl-coordinator 10.0.0.1:52600
```

`--jaccl-devices[i][j]` is the RDMA interface on rank i that reaches rank j. Add
`--sharding pipeline` to split by layers instead of by tensors.

Start-up and prefill progress is at `<uds>.metrics` (or the port after `--port`):

```
curl --unix-socket /tmp/qwen.sock.metrics http://x/
```

When the model fails, or shows no sign of life for `--stall-timeout` seconds, the process exits
with status 1. Nothing restarts it.

`nix build` makes a self-contained bundle for macOS 26+ on Apple silicon. `exo-lm --help` lists
every flag.
