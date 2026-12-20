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
installed, for macOS 26+ on Apple silicon. It needs nothing on the machine it runs on. Unpack it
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

## Start-up progress

From the start of the process, before the API exists, a rank says where it is in its start on a
listener of its own: `<uds>.metrics`, or the port after `--port`. Once it serves, the same
listener says how far each request's prefill is:

```
curl --unix-socket /tmp/qwen.sock.metrics http://x/
{"began": ..., "now": ..., "elapsed_s": 13.8, "ranks": {"0": {"stage": "warmup", "at": ...,
  "seconds": {"front": 2.9, "weights": 6.4, "warmup": 4.6},
  "bytes_read": 20402204271, "bytes_total": 20402204271,
  "prompt_progress": {"<request id>": {"total": 28227, "cache": 20480, "processed": 24576,
    "began": ..., "time_ms": 2802, "tokens_per_s": 1461.8, "finished": false}}}}}
```

`GET /events` is the same as Server-Sent Events (`state`, then each `stage`, `load` and
`prefill`), and `GET /metrics` as Prometheus text (`exo_lm_*`). The stages are `front`, `connect`
(several ranks), `weights`, `warmup` and `ready`. A request's row counts prompt tokens: `cache`
came from the prefix cache, and `processed` includes them; it moves once per 4096 tokens, and the
last 16 finished rows are kept. A rank reports only itself; a rank other than 0 listens only if it
is given `--uds` or `--port`. Two limits: the bytes are the loaded layers' share of the weights,
not bytes counted off the disk, and while a rank waits for the others to connect (`connect`) the
listener doesn't answer, because MLX holds the interpreter there.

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
- Nothing restarts. When the model fails, or shows no sign of life for `--stall-timeout` seconds,
  requests in flight end with an error and the process exits with status 1. Whatever started it
  decides what happens next. The timeout runs from the start of the process, so it is also how
  long the other ranks have to join (start rank 0 first: the others connect to it), and it must
  cover the model's first forward pass.
- Model families (`exo.engine.models`) are recognised by the model's Hugging Face id, so serve
  a model under another name with `--served-model-name`, not by renaming its directory.
