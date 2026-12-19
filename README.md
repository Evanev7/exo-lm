# exo-lm

Load one MLX model and serve its tokens over HTTP, like `vllm serve`. One command, one model,
one process per machine; everything comes in on the command line.

```
exo-lm mlx-community/Qwen3.6-35B-A3B-4bit --uds /tmp/qwen.sock
curl --unix-socket /tmp/qwen.sock http://x/v1/chat/completions \
  -d '{"model": "mlx-community/Qwen3.6-35B-A3B-4bit", "messages": [{"role": "user", "content": "hi"}]}'
```

`MODEL` is a directory, or a Hugging Face id whose snapshot is already in the Hugging Face
cache. Nothing is downloaded. `exo-lm --help` lists every flag.

## The bundle

`nix build` makes `result/exo-lm-macos-arm64-<rev>.tar.gz`: a relocatable CPython with everything
installed, for macOS 15+ on Apple silicon. It needs nothing on the machine it runs on. Unpack it
anywhere and run `exo-lm-macos-arm64/bin/exo-lm` (or a symlink to it). Any system with Nix builds
it; `build/bundle.nix` says how.

## What it serves

| | |
| --- | --- |
| OpenAI | `/v1/chat/completions`, `/v1/responses`, `/v1/models` |
| Claude | `/v1/messages` |
| Ollama | `/ollama/api/chat`, `/ollama/api/generate`, `/ollama/api/tags`, `/ollama/api/show`, `/ollama/api/ps`, `/ollama/api/version` |
| exo | `/bench/chat/completions` (unparsed text, with generation statistics), `/v1/cancel/{id}` (the id of a response), `/health` |

It listens on `--host`/`--port` (127.0.0.1:8000) or on a unix socket with `--uds`. The socket
exists once the model is loaded and warmed up, so its appearing means the server is ready.

## Several machines

Run the same command on each machine with its own `--rank`. Rank 0 serves the API; the other
ranks listen to nothing and only join the group.

Tensor parallel over RDMA (MLX's JACCL, between Macs joined by Thunderbolt):

```
# rank 0, at 10.0.0.1
exo-lm MODEL --rank 0 --uds /tmp/model.sock \
  --jaccl-devices '[[null,"rdma_en7"],["rdma_en7",null]]' --jaccl-coordinator 0.0.0.0:52600
# rank 1
exo-lm MODEL --rank 1 \
  --jaccl-devices '[[null,"rdma_en7"],["rdma_en7",null]]' --jaccl-coordinator 10.0.0.1:52600
```

`--jaccl-devices[i][j]` is the RDMA interface on rank i that reaches rank j. Rank 0 listens on
the coordinator address and the others connect to it, to set the RDMA connections up.

`--sharding pipeline` gives each rank a run of whole layers instead (`--layers START:END`, an
equal share by default). `--ring-hosts IP:PORT,...` joins the ranks over TCP (MLX's ring)
instead of RDMA: every rank's address in rank order, as this rank reaches it.

## How it runs

- The model lives on the process's main thread (`exo.engine.runner`); the API is a second
  thread (`exo.api`). A request goes into the engine's mailbox and its chunks come back to the
  event loop.
- Every rank runs every request, so every rank must hear of it. Rank 0 broadcasts requests and
  cancellations to the others over the same MLX group the model's tensors travel on
  (`exo.engine.ranks`); there is no other connection between the ranks. An idle
  model's ranks check for a request every `--idle-sync-ms` (5).
- Nothing restarts. When the model fails, or makes no progress for `--stall-timeout` seconds
  (another rank is gone, say), requests in flight end with an error and the process exits with
  status 1. Whatever started it decides what happens next.
- Model families (`exo.engine.models`) are recognised by the model's Hugging Face id, so serve
  a model under another name with `--served-model-name`, not by renaming its directory.
