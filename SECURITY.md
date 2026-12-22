# Security

## Reporting a vulnerability

Please don't open a public issue for a security problem. Report it privately
through this repository's **Security** tab (private vulnerability reporting).
Include the file or request that triggers it, and the build you ran.

## What is untrusted

Every input below is treated as hostile. A bad one must produce a clean error and
exit code 1 or 2, never a panic, an abort or an out-of-bounds read.

| input | where it enters | what protects it |
|---|---|---|
| GGUF and QUF model files | `llz run`, `info`, `unpack`, `serve` | header counts checked against the bytes that remain; metadata nesting capped at 8; tensor extents checked against the file length in `u128` before any slice; a `general.alignment` that is not a power of two is refused |
| Goose plan files | `llz run --plan` | JSON nesting capped at 64; the plan compiler's own recursion capped at 8 |
| HTTP requests to `llz serve` | `127.0.0.1` only | see below |
| Unpacked tensor names | `llz unpack` | every byte outside `[A-Za-z0-9._-]` becomes `_`, so a name cannot leave the output directory; Windows device names (`NUL`, `COM1`, `nul.weight`) are written under a prefix |
| GPU and NPU driver replies | `llz devices`, Level Zero and OpenCL loaders | driver and device counts are clamped; the reply's structure type is checked; the DLL is loaded only from `System32` |
| Reference sources for the test oracle | `tools/fetch_ggml_reference.sh` | each file must match a pinned SHA-256 before anything is compiled |

Run the parser contract yourself:

```bash
python tools/fuzz_gguf.py --engine loader --cases 400
python tools/fuzz_gguf.py --engine plan --cases 150
```

## The HTTP server (`llz serve`)

The socket is reachable by every local process, and by any web page the user opens
in a browser, so each request is checked before it is answered:

- Loopback only. A non-loopback `--host` is refused at startup.
- The `Host` header must name this machine, and exactly one `Host` header may be sent.
  That defeats DNS rebinding.
- Any `Origin` header is refused, so no browser ever receives a CORS grant.
- Bodies must be `application/json`. Chunked bodies are refused, and
  `Content-Length` must be plain decimal digits.
- Headers are capped at 16 KiB and bodies at 1 MiB. A whole request must arrive
  within 30 seconds, so a client trickling bytes cannot hold the single accept loop.
- `LLZ_API_KEY` requires `Authorization: Bearer <key>` on every route except
  `GET /health`. The comparison is constant time.

Known limits, stated plainly:

- **Without `LLZ_API_KEY`, every local process can use the server.** The server
  prints a warning at startup when no key is set.
- **There is no TLS.** Loopback traffic is not encrypted, and the server is not
  meant to be exposed beyond the machine.
- **One request runs at a time.** A slow request queues the others, for at most the
  30-second deadline plus one read timeout (15 seconds).

## Compute threads

A kernel task that panics on the thread pool fails the step that ran it: the panic
is re-raised on the calling thread once every worker has left the round. It does
not hang the process, and it does not unwind while workers still write into the
caller's buffers.

The Rust-to-Zig boundary asserts the lengths each kernel reads before the call: GEMV
activations, outputs and scratch; RMSNorm, RoPE and SiLU; attention over the plain and
the QUF caches, every residual slot included; and the quantize and dequantize
wrappers. Weight sizes are checked when a tensor is loaded. The Zig kernels trust
those lengths.

## Build and supply chain

The Rust host has no third-party crates. The only fetched code is the llama.cpp
reference used by the test oracle, and it is pinned to one commit and verified
against SHA-256 digests. Nothing fetched is linked into the shipped binary.
