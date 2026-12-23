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
Claude (`/v1/messages`) and Ollama (`/ollama/api/...`). `/v1/completions` takes a prompt as
it is, with no chat template, and answers with vLLM's `prompt_logprobs`: the likeliest tokens
at every position of the prompt, to compare the model with another server running it.

With `EXO_LM_API_KEY` set, the API answers only requests that carry it, as
`Authorization: Bearer KEY` or `x-api-key: KEY`; `/health` and the progress listener below stay
open. Without it there is no authentication: whoever can reach the socket can use the model.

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

`--jaccl-devices[i][j]` is the RDMA interface on rank i that reaches rank j, or a list of them
where two cables join the pair (`["rdma_en2","rdma_en3"]`). `--jaccl-ring` runs the ranks as a
ring, each talking only to rank - 1 and rank + 1, instead of as a mesh. Add
`--sharding pipeline` to split by layers instead of by tensors.

Over TCP instead, give every rank's address with `--ring-hosts`, and with `--ring-source-ip`
the local address a rank connects to the next one from, if the OS would pick the wrong one.

With `--drafter`, a drafter made for the model proposes a request's next tokens and the model
checks several of them in one pass: the same answer, sooner.

```
exo-lm mlx-community/Qwen3.6-35B-A3B-4bit --drafter mlx-community/Qwen3.6-35B-A3B-DFlash2-4bit
```

The drafter is a directory or a Hugging Face id already in the cache, as the model is. DFlash,
DFlash 2 and DSpark drafters load (DSpark as vLLM's speculators library writes it), for any
model whose layers pass one hidden state a token. The model's own sampler picks every token,
from the distribution it has without a drafter; on real weights a greedy answer can still part
from the undrafted one where two tokens are nearly tied, as it can between one rank and two.
Requests generating together are drafted for together. `--draft-tokens` sets how many tokens
are drafted for each at a step.

A model split across ranks takes `--drafter` on every rank. Rank 0 holds the drafter and drafts
for them all; the other ranks need its `config.json` alone. (Not Muse Spark by `--sharding
tensor`, which splits the head the drafter reads.)

Start-up and prefill progress is at `<uds>.metrics` (or the port after `--port`):

```
curl --unix-socket /tmp/qwen.sock.metrics http://x/
```

When the model fails, or shows no sign of life for `--stall-timeout` seconds, the process exits
with status 1. Nothing restarts it.

`nix build` makes a self-contained bundle for macOS 26+ on Apple silicon. `exo-lm --help` lists
every flag.
