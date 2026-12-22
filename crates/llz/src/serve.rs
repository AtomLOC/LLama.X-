//! `llz serve`: an OpenAI-compatible HTTP endpoint over one loaded model.
//!
//! Routes: `GET /health`, `GET /v1/models`, `POST /v1/completions` and
//! `POST /v1/chat/completions`, with `stream: true` as server-sent events.
//! Chat renders one of two built-in templates (ChatML, Llama 3), chosen from
//! the GGUF's own `tokenizer.chat_template`; other templates are refused there.
//!
//! Threat model. The socket is reachable by every local process, and through a
//! browser by any web page the user opens, so every request is treated as hostile:
//!   - loopback only, enforced at startup;
//!   - the Host header must name this machine, which defeats DNS rebinding;
//!   - any Origin header is refused, so no browser ever gets a CORS grant;
//!   - POST bodies must be application/json, which a cross-site page cannot send
//!     without a preflight this server never answers;
//!   - headers, bodies and prompts are size-capped, and chunked bodies are refused
//!     rather than parsed; a whole request must arrive within 30 seconds, because
//!     the one accept loop would otherwise belong to whichever client trickles
//!     bytes slowest;
//!   - an optional bearer key (`LLZ_API_KEY`, not a flag: argv is visible to other
//!     users) is compared in constant time. `GET /health` is exempt: it reveals
//!     nothing but "ok", and the Host and Origin checks still apply to it.
//!
//! One request runs at a time, because the runner owns the KV cache. Each request
//! starts from an empty cache; prompts are not reused across requests.

use std::cell::Cell;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::json::{arr, num, obj, s, Json};
use crate::model::{GenParams, Runner};
use crate::tokenizer::{Tokenizer, Utf8Stream};

/// Request line plus headers.
const MAX_HEAD_BYTES: usize = 16 * 1024;
/// Request body. A prompt filling a 2048-token context is about 8 KB of text.
const MAX_BODY_BYTES: usize = 1024 * 1024;
/// Completion length when the request does not give one (still capped by context).
const DEFAULT_MAX_TOKENS: usize = 256;
/// Longest a single read may wait for the client.
const READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Longest a whole request may take to arrive, headers and body together. The read
/// timeout bounds each read, not the request: a client sending one byte every few
/// seconds would otherwise hold the one accept loop for as long as it liked.
const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
/// Stop sequences per request, and the longest one in bytes.
const MAX_STOPS: usize = 4;
const MAX_STOP_BYTES: usize = 64;

/// The chat templates the server renders itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChatTemplate {
    ChatMl,
    Llama3,
}

impl ChatTemplate {
    /// Pick a template from the GGUF's `tokenizer.chat_template` text, if it is one we know.
    pub fn detect(template: Option<&str>) -> Option<ChatTemplate> {
        let t = template?;
        if t.contains("<|im_start|>") {
            Some(ChatTemplate::ChatMl)
        } else if t.contains("<|start_header_id|>") {
            Some(ChatTemplate::Llama3)
        } else {
            None
        }
    }

    /// The text that closes an assistant turn; generation stops on it.
    fn turn_end(self) -> &'static str {
        match self {
            ChatTemplate::ChatMl => "<|im_end|>",
            ChatTemplate::Llama3 => "<|eot_id|>",
        }
    }

    /// Render the conversation and open the assistant turn. `begin_of_text` is set
    /// when the tokenizer does not add BOS itself, so the marker is written here.
    pub fn render(self, messages: &[(String, String)], begin_of_text: bool) -> String {
        let mut out = String::new();
        match self {
            ChatTemplate::ChatMl => {
                for (role, content) in messages {
                    out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplate::Llama3 => {
                if begin_of_text {
                    out.push_str("<|begin_of_text|>");
                }
                for (role, content) in messages {
                    out.push_str(&format!(
                        "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                    ));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        }
        out
    }
}

/// What the server is willing to do, fixed at startup.
pub struct ServeConfig {
    pub model_id: String,
    pub api_key: Option<String>,
    pub chat: Option<ChatTemplate>,
}

/// A refusal with the HTTP status it should carry.
#[derive(Debug)]
struct ApiError {
    status: u16,
    message: String,
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError { status: 400, message: message.into() }
}

fn refuse(status: u16, message: impl Into<String>) -> ApiError {
    ApiError { status, message: message.into() }
}

struct Request {
    method: String,
    path: String,
    /// Names are lowercased on the way in.
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

fn find_head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// One read from the client. Refused once the request has used up its time, and a
/// read that times out is a 408 rather than a malformed request.
fn read_some<R: Read>(conn: &mut R, buf: &mut [u8], started: Instant, what: &str) -> Result<usize, ApiError> {
    if started.elapsed() >= REQUEST_DEADLINE {
        return Err(refuse(408, "the request took too long to arrive"));
    }
    conn.read(buf).map_err(|e| match e.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => refuse(408, "the request took too long to arrive"),
        _ => bad(format!("could not read the {what}")),
    })
}

/// Read one request. Every failure is a `Result` the caller answers; nothing panics.
/// `started` is when the connection was accepted; the whole request must arrive
/// within [`REQUEST_DEADLINE`] of it.
fn read_request<R: Read>(conn: &mut R, started: Instant) -> Result<Request, ApiError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(pos) = find_head_end(&buf) {
            break pos;
        }
        if buf.len() > MAX_HEAD_BYTES {
            return Err(refuse(431, "request headers are too large"));
        }
        let n = read_some(conn, &mut chunk, started, "request")?;
        if n == 0 {
            return Err(bad("connection closed before the request was complete"));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    if head_end > MAX_HEAD_BYTES {
        return Err(refuse(431, "request headers are too large"));
    }

    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| bad("request head is not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let mut parts = lines.next().unwrap_or("").split(' ');
    let (method, path, version) = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(p), Some(v), None) => (m, p, v),
        _ => return Err(bad("malformed request line")),
    };
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(bad("unsupported HTTP version"));
    }

    let mut headers = Vec::new();
    for line in lines {
        let (name, value) = line.split_once(':').ok_or_else(|| bad("malformed header line"))?;
        if name.is_empty() || name.contains(' ') || name.contains('\t') {
            return Err(bad("malformed header name"));
        }
        headers.push((name.to_ascii_lowercase(), value.trim().to_string()));
    }

    if headers.iter().any(|(k, _)| k == "transfer-encoding") {
        return Err(refuse(501, "chunked request bodies are not supported; send Content-Length"));
    }
    // RFC 9112: a request with two Host headers is malformed, and the Host check
    // below reads only the first one.
    if headers.iter().filter(|(k, _)| k == "host").count() > 1 {
        return Err(bad("more than one Host header"));
    }
    // Two Content-Length headers that disagree are how request smuggling works; refuse both.
    // The value is 1*DIGIT by RFC 9110; `+5` or `0x10` is refused, not read as a number a
    // proxy in front of this server might read differently.
    let mut lengths = headers.iter().filter(|(k, _)| k == "content-length").map(|(_, v)| v.as_str());
    let content_length = match lengths.next() {
        None => 0,
        Some(first) => {
            if lengths.any(|other| other != first) {
                return Err(bad("conflicting Content-Length headers"));
            }
            if first.is_empty() || !first.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad("Content-Length must be a plain decimal number"));
            }
            // A value too large for a usize is certainly too large to accept.
            first.parse::<usize>().unwrap_or(usize::MAX)
        }
    };
    if content_length > MAX_BODY_BYTES {
        return Err(refuse(413, "request body is too large"));
    }

    let mut body: Vec<u8> = buf[head_end + 4..].to_vec();
    body.truncate(content_length);
    while body.len() < content_length {
        let n = read_some(conn, &mut chunk, started, "request body")?;
        if n == 0 {
            return Err(bad("connection closed before the body was complete"));
        }
        let take = n.min(content_length - body.len());
        body.extend_from_slice(&chunk[..take]);
    }

    Ok(Request {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        body,
    })
}

/// The name part of a Host header value, without the port. IPv6 literals keep their colons.
fn host_name(value: &str) -> &str {
    if let Some(rest) = value.strip_prefix('[') {
        return rest.split(']').next().unwrap_or("");
    }
    match value.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => value,
    }
}

/// Whether a Host header names this machine. A rebinding page resolves its own
/// domain to 127.0.0.1 but still sends its own name in Host, which is refused here.
fn loopback_host(value: &str) -> bool {
    matches!(host_name(value), "127.0.0.1" | "localhost" | "::1")
}

/// Compare without an early exit, so the key's bytes do not leak through timing.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn json_body(req: &Request) -> Result<Json, ApiError> {
    let content_type = req.header("content-type").unwrap_or("");
    let media = content_type.split(';').next().unwrap_or("").trim();
    if !media.eq_ignore_ascii_case("application/json") {
        return Err(refuse(415, "Content-Type must be application/json"));
    }
    let text = std::str::from_utf8(&req.body).map_err(|_| bad("body is not UTF-8"))?;
    let json = Json::parse(text).map_err(|e| bad(format!("body is not valid JSON: {e}")))?;
    match json {
        Json::Obj(_) => Ok(json),
        _ => Err(bad("body must be a JSON object")),
    }
}

/// An optional number in `[lo, hi]`; absent or null takes the default.
fn opt_num(body: &Json, key: &str, dflt: f64, lo: f64, hi: f64) -> Result<f64, ApiError> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(dflt),
        Some(v) => {
            let x = v.as_f64().ok_or_else(|| bad(format!("`{key}` must be a number")))?;
            if x.is_finite() && (lo..=hi).contains(&x) {
                Ok(x)
            } else {
                Err(bad(format!("`{key}` must be between {lo} and {hi}")))
            }
        }
    }
}

/// An optional whole number in `[lo, hi]`.
fn opt_uint(body: &Json, key: &str, dflt: u64, lo: u64, hi: u64) -> Result<u64, ApiError> {
    let x = opt_num(body, key, dflt as f64, lo as f64, hi as f64)?;
    if x.fract() != 0.0 {
        return Err(bad(format!("`{key}` must be a whole number")));
    }
    Ok(x as u64)
}

fn parse_messages(body: &Json) -> Result<Vec<(String, String)>, ApiError> {
    let items = body
        .get("messages")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| bad("`messages` must be an array"))?;
    if items.is_empty() {
        return Err(bad("`messages` must not be empty"));
    }
    let mut out = Vec::with_capacity(items.len());
    for m in items {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad("each message needs a string `role`"))?;
        if !matches!(role, "system" | "user" | "assistant") {
            return Err(bad(format!("unsupported role `{role}`")));
        }
        let content = m
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad("each message needs string `content`"))?;
        out.push((role.to_string(), content.to_string()));
    }
    Ok(out)
}

/// The token a turn-end marker encodes to, if it is exactly one token.
fn single_token(tok: &Tokenizer, text: &str) -> Option<u32> {
    let mut ids = Vec::new();
    tok.encode(text, &mut ids);
    ids.retain(|&t| t != tok.bos);
    (ids.len() == 1).then(|| ids[0])
}

/// The `stop` parameter: one string, or an array of up to [`MAX_STOPS`] non-empty
/// strings. Absent or null means none.
fn parse_stops(body: &Json) -> Result<Vec<String>, ApiError> {
    const SHAPE: &str = "`stop` must be a string or an array of strings";
    let items: Vec<&str> = match body.get("stop") {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Str(one)) => vec![one.as_str()],
        Some(Json::Arr(many)) => many
            .iter()
            .map(|v| v.as_str().ok_or_else(|| bad(SHAPE)))
            .collect::<Result<Vec<&str>, ApiError>>()?,
        Some(_) => return Err(bad(SHAPE)),
    };
    if items.len() > MAX_STOPS {
        return Err(bad(format!("at most {MAX_STOPS} stop sequences are accepted")));
    }
    if items.iter().any(|s| s.is_empty() || s.len() > MAX_STOP_BYTES) {
        return Err(bad(format!("each stop sequence must be 1 to {MAX_STOP_BYTES} bytes")));
    }
    Ok(items.into_iter().map(str::to_string).collect())
}

/// Cuts generated text at the first stop sequence. Text that could still grow into
/// one is held back, so a streamed reply never shows the client what is about to be cut.
#[derive(Default)]
struct StopMatcher {
    stops: Vec<String>,
    held: String,
    /// Set once a stop sequence has appeared; nothing after it is returned.
    hit: bool,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher { stops, held: String::new(), hit: false }
    }

    /// Add generated text and return the part that is now safe to send.
    fn push(&mut self, piece: &str) -> String {
        if self.hit {
            return String::new();
        }
        self.held.push_str(piece);
        let first = self.stops.iter().filter_map(|stop| self.held.find(stop.as_str())).min();
        if let Some(at) = first {
            self.hit = true;
            let safe = self.held[..at].to_string();
            self.held.clear();
            return safe;
        }
        let keep = self.stops.iter().map(|stop| partial_suffix(&self.held, stop)).max().unwrap_or(0);
        let cut = self.held.len() - keep;
        let safe = self.held[..cut].to_string();
        self.held.drain(..cut);
        safe
    }

    /// The text still held back once generation has ended without a stop sequence.
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The length of the longest suffix of `text` that is a proper prefix of `stop`: the
/// part that may be the start of a stop sequence whose end has not arrived yet.
fn partial_suffix(text: &str, stop: &str) -> usize {
    (1..stop.len().min(text.len() + 1))
        .rev()
        .find(|&n| stop.is_char_boundary(n) && text.ends_with(&stop[..n]))
        .unwrap_or(0)
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn send_event<S: Write>(conn: &mut S, payload: &Json) -> io::Result<()> {
    let line = payload.stringify(0).map_err(io::Error::other)?;
    conn.write_all(b"data: ")?;
    conn.write_all(line.as_bytes())?;
    conn.write_all(b"\n\n")?;
    conn.flush()
}

/// One streamed frame: completions carry `text`, chat carries a `delta`.
fn frame(chat: bool, id: &str, created: u64, model: &str, piece: &str, finish: Option<&str>, role: bool) -> Json {
    let finish_json = finish.map(s).unwrap_or(Json::Null);
    let choice = if chat {
        let mut delta = Vec::new();
        if role {
            delta.push(("role", s("assistant")));
        }
        if !piece.is_empty() {
            delta.push(("content", s(piece)));
        }
        obj(vec![("index", num(0.0)), ("delta", obj(delta)), ("finish_reason", finish_json)])
    } else {
        obj(vec![("index", num(0.0)), ("text", s(piece)), ("finish_reason", finish_json)])
    };
    obj(vec![
        ("id", s(id)),
        ("object", s(if chat { "chat.completion.chunk" } else { "text_completion" })),
        ("created", num(created as f64)),
        ("model", s(model)),
        ("choices", arr(vec![choice])),
    ])
}

/// A complete, non-streamed response.
/// `usage` is (prompt tokens, completion tokens).
fn full_response(chat: bool, id: &str, created: u64, model: &str, text: &str, finish: &str, usage: (usize, usize)) -> Json {
    let choice = if chat {
        obj(vec![
            ("index", num(0.0)),
            ("message", obj(vec![("role", s("assistant")), ("content", s(text))])),
            ("finish_reason", s(finish)),
        ])
    } else {
        obj(vec![
            ("index", num(0.0)),
            ("text", s(text)),
            ("finish_reason", s(finish)),
            ("logprobs", Json::Null),
        ])
    };
    obj(vec![
        ("id", s(id)),
        ("object", s(if chat { "chat.completion" } else { "text_completion" })),
        ("created", num(created as f64)),
        ("model", s(model)),
        ("choices", arr(vec![choice])),
        (
            "usage",
            obj(vec![
                ("prompt_tokens", num(usage.0 as f64)),
                ("completion_tokens", num(usage.1 as f64)),
                ("total_tokens", num((usage.0 + usage.1) as f64)),
            ]),
        ),
    ])
}

fn completions<S: Write>(
    conn: &mut S,
    req: &Request,
    runner: &mut Runner,
    tok: &Tokenizer,
    cfg: &ServeConfig,
    chat: bool,
) -> Result<usize, ApiError> {
    let body = json_body(req)?;

    let template = if chat {
        Some(cfg.chat.ok_or_else(|| {
            bad("this model's GGUF has no chat template the server can render; use /v1/completions")
        })?)
    } else {
        None
    };
    let prompt = match template {
        Some(t) => t.render(&parse_messages(&body)?, !tok.add_bos),
        None => body
            .get("prompt")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad("`prompt` must be a string"))?
            .to_string(),
    };

    let n_ctx = runner.n_ctx;
    let mut ids: Vec<u32> = Vec::new();
    tok.encode(&prompt, &mut ids);
    if ids.is_empty() {
        ids.push(runner.model.cfg.bos);
    }
    if ids.len() >= n_ctx {
        return Err(bad(format!("prompt is {} tokens; the context holds {n_ctx}", ids.len())));
    }
    let room = (n_ctx - ids.len()) as u64;

    // `max_completion_tokens` is the name newer OpenAI clients send; `max_tokens` wins if both appear.
    let max_key = match body.get("max_tokens") {
        None | Some(Json::Null) if body.get("max_completion_tokens").is_some() => "max_completion_tokens",
        _ => "max_tokens",
    };
    let max_tokens = opt_uint(&body, max_key, room.min(DEFAULT_MAX_TOKENS as u64), 1, room)?;
    let temperature = opt_num(&body, "temperature", 0.8, 0.0, 2.0)?;
    let top_p = opt_num(&body, "top_p", 0.95, 0.01, 1.0)?;
    let top_k = opt_uint(&body, "top_k", 40, 1, 1000)?;
    let repeat_penalty = opt_num(&body, "repeat_penalty", 1.1, 1.0, 2.0)?;
    let seed = opt_uint(&body, "seed", 1234, 0, 9_007_199_254_740_992)?;
    let stream = match body.get("stream") {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err(bad("`stream` must be true or false")),
    };
    let stops = parse_stops(&body)?;

    let params = GenParams {
        max_tokens: max_tokens as usize,
        temp: temperature as f32,
        top_k: top_k as usize,
        top_p: top_p as f32,
        repeat_penalty: repeat_penalty as f32,
        seed,
    };
    let end_id = template.and_then(|t| single_token(tok, t.turn_end()));
    let created = unix_now();
    let id = format!(
        "{}-{:x}",
        if chat { "chatcmpl" } else { "cmpl" },
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
    );
    let gone = Cell::new(false);
    let stopped = Cell::new(false);
    let mut utf8 = Utf8Stream::default();
    let mut matcher = StopMatcher::new(stops);
    let mut text = String::new();
    if stream {
        let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
        if conn.write_all(head).and_then(|_| conn.flush()).is_err() {
            gone.set(true);
        }
        if chat && !gone.get() && send_event(conn, &frame(true, &id, created, &cfg.model_id, "", None, true)).is_err() {
            gone.set(true);
        }
    }

    let (out, _) = runner.generate_until(
        &ids,
        &params,
        |t| gone.get() || stopped.get() || Some(t) == end_id,
        |t| {
            let raw = utf8.push(&tok.decode_bytes(&[t], false));
            let piece = matcher.push(&raw);
            if matcher.hit {
                stopped.set(true);
            }
            if piece.is_empty() {
                return;
            }
            if !stream {
                text.push_str(&piece);
            } else if !gone.get()
                && send_event(conn, &frame(chat, &id, created, &cfg.model_id, &piece, None, false)).is_err()
            {
                gone.set(true);
            }
        },
    );

    let finish = if !stopped.get() && out.len() >= params.max_tokens { "length" } else { "stop" };
    // What the decoder and the matcher still hold: an incomplete UTF-8 tail, and any
    // text kept back as a possible start of a stop sequence that never completed.
    let mut tail = matcher.push(&utf8.finish());
    tail.push_str(&matcher.finish());
    if stream {
        if !gone.get() {
            if !tail.is_empty() {
                let _ = send_event(conn, &frame(chat, &id, created, &cfg.model_id, &tail, None, false));
            }
            let _ = send_event(conn, &frame(chat, &id, created, &cfg.model_id, "", Some(finish), false));
            let _ = conn.write_all(b"data: [DONE]\n\n");
            let _ = conn.flush();
        }
    } else {
        text.push_str(&tail);
        let json = full_response(chat, &id, created, &cfg.model_id, &text, finish, (ids.len(), out.len()));
        let _ = respond_json(conn, 200, &json);
    }
    Ok(out.len())
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        _ => "Internal Server Error",
    }
}

fn respond<S: Write>(conn: &mut S, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    conn.write_all(head.as_bytes())?;
    conn.write_all(body)?;
    conn.flush()
}

fn respond_json<S: Write>(conn: &mut S, status: u16, value: &Json) -> io::Result<()> {
    let text = value.stringify(0).unwrap_or_else(|_| String::from("{}"));
    respond(conn, status, "application/json", text.as_bytes())
}

fn respond_error<S: Write>(conn: &mut S, err: &ApiError) {
    let kind = match err.status {
        401 => "authentication_error",
        s if s >= 500 => "server_error",
        _ => "invalid_request_error",
    };
    let body = obj(vec![("error", obj(vec![("message", s(&err.message)), ("type", s(kind))]))]);
    let _ = respond_json(conn, err.status, &body);
}

fn dispatch<S: Write>(
    conn: &mut S,
    req: &Request,
    runner: &mut Runner,
    tok: &Tokenizer,
    cfg: &ServeConfig,
) -> Result<usize, ApiError> {
    if req.header("origin").is_some() {
        return Err(refuse(403, "browser requests are not accepted"));
    }
    match req.header("host") {
        Some(h) if loopback_host(h) => {}
        _ => return Err(refuse(403, "Host must be localhost, 127.0.0.1 or ::1")),
    }
    // /health is exempt from the key: it reveals nothing beyond "ok", and a runtime
    // probe must be able to read it before it has a key to send.
    let health = req.method == "GET" && req.path == "/health";
    if let Some(key) = cfg.api_key.as_deref().filter(|_| !health) {
        let want = format!("Bearer {key}");
        let got = req.header("authorization").unwrap_or("");
        if !constant_time_eq(got.as_bytes(), want.as_bytes()) {
            return Err(refuse(401, "missing or wrong API key"));
        }
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let _ = respond_json(conn, 200, &obj(vec![("status", s("ok"))]));
            Ok(0)
        }
        ("GET", "/v1/models") => {
            let model = obj(vec![
                ("id", s(&cfg.model_id)),
                ("object", s("model")),
                ("created", num(0.0)),
                ("owned_by", s("llz")),
            ]);
            let _ = respond_json(conn, 200, &obj(vec![("object", s("list")), ("data", arr(vec![model]))]));
            Ok(0)
        }
        ("POST", "/v1/completions") => completions(conn, req, runner, tok, cfg, false),
        ("POST", "/v1/chat/completions") => completions(conn, req, runner, tok, cfg, true),
        (_, "/health") | (_, "/v1/models") | (_, "/v1/completions") | (_, "/v1/chat/completions") => {
            Err(refuse(405, "method not allowed for this route"))
        }
        _ => Err(refuse(404, "no such route")),
    }
}

/// Serve one request on one connection, then close it.
pub fn handle<S: Read + Write>(conn: &mut S, runner: &mut Runner, tok: &Tokenizer, cfg: &ServeConfig) {
    let started = Instant::now();
    let req = match read_request(conn, started) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("llz serve: refused a malformed request ({})", e.status);
            respond_error(conn, &e);
            return;
        }
    };
    let label = format!("{} {}", req.method, req.path);
    match dispatch(conn, &req, runner, tok, cfg) {
        Ok(tokens) => eprintln!("llz serve: {label} 200 {tokens} tokens {:.2}s", started.elapsed().as_secs_f64()),
        Err(e) => {
            eprintln!("llz serve: {label} {}", e.status);
            respond_error(conn, &e);
        }
    }
}

/// Bind and serve until the process is stopped. Loopback addresses only.
pub fn run(addr: SocketAddr, mut runner: Runner, tok: Tokenizer, cfg: ServeConfig) -> Result<(), String> {
    if !addr.ip().is_loopback() {
        return Err(format!("refusing to listen on {addr}: llz serve is loopback-only"));
    }
    let listener = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    eprintln!(
        "llz serve: `{}` on http://{addr} (context {}, chat {}, API key {})",
        cfg.model_id,
        runner.n_ctx,
        if cfg.chat.is_some() { "on" } else { "off" },
        if cfg.api_key.is_some() { "required" } else { "off" },
    );
    if cfg.api_key.is_none() {
        eprintln!("llz serve: no LLZ_API_KEY is set, so any process on this machine can call this server");
    }
    for conn in listener.incoming() {
        let mut conn = match conn {
            Ok(c) => c,
            Err(e) => {
                eprintln!("llz serve: accept failed: {e}");
                continue;
            }
        };
        let _ = conn.set_read_timeout(Some(READ_TIMEOUT));
        let _ = conn.set_write_timeout(Some(WRITE_TIMEOUT));
        handle(&mut conn, &mut runner, &tok, &cfg);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;
    use std::io::Cursor;

    const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tiny-q4_0-quf12r.quf");

    /// An in-memory connection: the client's bytes in, the server's bytes out.
    struct Duplex {
        input: Cursor<Vec<u8>>,
        output: Vec<u8>,
    }

    impl Read for Duplex {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.input.read(buf)
        }
    }

    impl Write for Duplex {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.output.write(buf)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn post(path: &str, host: &str, body: &str) -> String {
        format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    fn get(path: &str, host: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n")
    }

    fn tiny_runner() -> (Runner, Tokenizer) {
        let model = Model::load(TINY, 1).expect("tiny fixture loads");
        let tok = model.tok.clone();
        (Runner::new(model, 128).expect("tiny runner builds"), tok)
    }

    fn cfg(chat: Option<ChatTemplate>, key: Option<&str>) -> ServeConfig {
        ServeConfig {
            model_id: "tiny".to_string(),
            api_key: key.map(str::to_string),
            chat,
        }
    }

    /// Serve one request through `handle`; returns (status line, body).
    fn exchange(request: &str, cfg: &ServeConfig) -> (String, String) {
        let (mut runner, tok) = tiny_runner();
        let mut conn = Duplex {
            input: Cursor::new(request.as_bytes().to_vec()),
            output: Vec::new(),
        };
        handle(&mut conn, &mut runner, &tok, cfg);
        let raw = String::from_utf8_lossy(&conn.output).into_owned();
        let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
        (head.lines().next().unwrap_or("").to_string(), body.to_string())
    }

    fn parse_request(raw: &str) -> Result<Request, ApiError> {
        read_request(&mut Cursor::new(raw.as_bytes().to_vec()), Instant::now())
    }

    #[test]
    fn a_request_that_arrives_too_slowly_is_refused_with_408() {
        // Accepted before the deadline began: the first read is already out of time.
        let accepted = Instant::now()
            .checked_sub(REQUEST_DEADLINE + Duration::from_secs(1))
            .expect("the machine has been up longer than the deadline");
        let raw = get("/health", "127.0.0.1");
        let err = read_request(&mut Cursor::new(raw.into_bytes()), accepted).err();
        assert_eq!(err.map(|e| e.status), Some(408));
    }

    #[test]
    fn content_length_is_plain_digits_and_huge_values_are_413() {
        let signed = "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: +2\r\n\r\nab";
        assert_eq!(parse_request(signed).err().map(|e| e.status), Some(400));
        let hex = "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0x2\r\n\r\nab";
        assert_eq!(parse_request(hex).err().map(|e| e.status), Some(400));
        let huge = "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999999999999999999999\r\n\r\n";
        assert_eq!(parse_request(huge).err().map(|e| e.status), Some(413));
    }

    #[test]
    fn a_second_host_header_is_refused() {
        // The Host check reads one value; two of them is a request to refuse, not to guess at.
        let two = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: evil.example\r\n\r\n";
        assert_eq!(parse_request(two).err().map(|e| e.status), Some(400));
    }

    #[test]
    fn stop_sequences_are_checked_for_shape_and_size() {
        let parse = |body: &str| parse_stops(&Json::parse(body).expect("test body is JSON"));
        assert_eq!(parse("{}").expect("absent is fine"), Vec::<String>::new());
        assert_eq!(parse("{\"stop\":null}").expect("null is fine"), Vec::<String>::new());
        assert_eq!(parse("{\"stop\":\"\\n\"}").expect("one string"), vec!["\n".to_string()]);
        assert_eq!(parse("{\"stop\":[\"a\",\"b\"]}").expect("two strings").len(), 2);
        let too_long = format!("{{\"stop\":\"{}\"}}", "x".repeat(MAX_STOP_BYTES + 1));
        for bad in [
            "{\"stop\":5}",
            "{\"stop\":[1]}",
            "{\"stop\":[\"\"]}",
            "{\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}",
            too_long.as_str(),
        ] {
            assert_eq!(parse(bad).err().map(|e| e.status), Some(400), "{bad}");
        }
    }

    #[test]
    fn stop_matcher_cuts_at_the_first_sequence_and_holds_back_partial_matches() {
        // A possible start of "END" is held until the next piece settles it.
        let mut m = StopMatcher::new(vec!["END".to_string()]);
        assert_eq!(m.push("Hello E"), "Hello ");
        assert!(!m.hit);
        assert_eq!(m.push("ND! later"), "");
        assert!(m.hit);
        assert_eq!(m.push("more"), "", "nothing after the stop is ever sent");
        assert_eq!(m.finish(), "");

        // A partial match that turns out not to be one is released in full.
        let mut m = StopMatcher::new(vec!["END".to_string()]);
        assert_eq!(m.push("EN"), "");
        assert_eq!(m.push("X"), "ENX");
        assert!(!m.hit);

        // A stop split across three pieces, and a multi-byte stop split mid-character.
        let mut m = StopMatcher::new(vec!["</s>".to_string()]);
        assert_eq!(m.push("a<"), "a");
        assert_eq!(m.push("/"), "");
        assert_eq!(m.push("s>b"), "");
        assert!(m.hit);
        let mut m = StopMatcher::new(vec!["é!".to_string()]);
        assert_eq!(m.push("café"), "caf");
        assert_eq!(m.push("!"), "");
        assert!(m.hit);

        // Several stops: the earliest in the text wins, whichever is listed first.
        let mut m = StopMatcher::new(vec!["two".to_string(), "one".to_string()]);
        assert_eq!(m.push("one two"), "");
        assert!(m.hit);
        let mut m = StopMatcher::new(vec!["two".to_string(), "one".to_string()]);
        assert_eq!(m.push("ab one"), "ab ");
    }

    #[test]
    fn completions_stop_at_a_sequence_and_report_it() {
        let base = cfg(None, None);
        let plain = "{\"prompt\":\"The capital\",\"max_tokens\":12,\"temperature\":0}";
        let (_, reply) = exchange(&post("/v1/completions", "127.0.0.1", plain), &base);
        let full = Json::parse(&reply)
            .ok()
            .and_then(|j| j.get("choices").and_then(|c| c.as_arr()).and_then(|c| c.first()).and_then(|c| c.get("text")).and_then(|t| t.as_str()).map(str::to_string))
            .expect("the unstopped reply has text");
        let needle: String = full.chars().skip(2).take(3).collect();
        assert!(!needle.is_empty(), "the fixture must produce text to cut, got {full:?}");
        let cut = full.find(&needle).expect("needle was taken from the text");
        let body = format!("{{\"prompt\":\"The capital\",\"max_tokens\":12,\"temperature\":0,\"stop\":[\"{needle}\"]}}");
        let (status, reply) = exchange(&post("/v1/completions", "127.0.0.1", &body), &base);
        assert!(status.contains(" 200 "), "{status} {reply}");
        let json = Json::parse(&reply).expect("reply is JSON");
        let choice = json.get("choices").and_then(|c| c.as_arr()).and_then(|c| c.first()).expect("one choice");
        assert_eq!(choice.get("text").and_then(|t| t.as_str()), Some(&full[..cut]));
        assert_eq!(choice.get("finish_reason").and_then(|t| t.as_str()), Some("stop"));
    }

    #[test]
    fn max_completion_tokens_is_honoured_when_max_tokens_is_absent() {
        let body = "{\"prompt\":\"The capital\",\"max_completion_tokens\":3,\"temperature\":0}";
        let (status, reply) = exchange(&post("/v1/completions", "127.0.0.1", body), &cfg(None, None));
        assert!(status.contains(" 200 "), "{status} {reply}");
        let used = Json::parse(&reply)
            .ok()
            .and_then(|j| j.get("usage").and_then(|u| u.get("completion_tokens")).and_then(|v| v.as_usize()))
            .unwrap_or(99);
        assert!(used <= 3, "max_completion_tokens was 3, got {used}");
    }

    #[test]
    fn host_must_name_this_machine() {
        for ok in ["127.0.0.1", "127.0.0.1:8080", "localhost:8080", "localhost", "[::1]:8080", "[::1]"] {
            assert!(loopback_host(ok), "{ok} should pass");
        }
        for bad in ["evil.com", "evil.com:8080", "127.0.0.1.evil.com", "localhost.evil.com:80", "", "127.0.0.2"] {
            assert!(!loopback_host(bad), "{bad} should be refused");
        }
    }

    #[test]
    fn reads_a_post_with_its_body() {
        let req = parse_request(&post("/v1/completions", "127.0.0.1:8080", "{\"prompt\":\"hi\"}")).expect("parses");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/completions");
        assert_eq!(req.header("content-type"), Some("application/json"));
        assert_eq!(req.body, b"{\"prompt\":\"hi\"}");
    }

    #[test]
    fn refuses_chunked_bodies_and_conflicting_lengths() {
        let chunked = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        assert_eq!(parse_request(chunked).err().map(|e| e.status), Some(501));
        let conflicting = "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\nab";
        assert_eq!(parse_request(conflicting).err().map(|e| e.status), Some(400));
    }

    #[test]
    fn caps_headers_and_bodies() {
        let big_head = format!("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: {}\r\n\r\n", "a".repeat(MAX_HEAD_BYTES));
        assert_eq!(parse_request(&big_head).err().map(|e| e.status), Some(431));
        let big_body = format!("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY_BYTES + 1);
        assert_eq!(parse_request(&big_body).err().map(|e| e.status), Some(413));
    }

    #[test]
    fn chat_templates_are_detected_and_rendered() {
        assert_eq!(ChatTemplate::detect(Some("{{ '<|im_start|>' }}")), Some(ChatTemplate::ChatMl));
        assert_eq!(ChatTemplate::detect(Some("<|start_header_id|>")), Some(ChatTemplate::Llama3));
        assert_eq!(ChatTemplate::detect(Some("[INST] x [/INST]")), None);
        assert_eq!(ChatTemplate::detect(None), None);
        let msgs = vec![
            ("system".to_string(), "Be brief.".to_string()),
            ("user".to_string(), "Hi".to_string()),
        ];
        assert_eq!(
            ChatTemplate::ChatMl.render(&msgs, false),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            ChatTemplate::Llama3.render(&msgs[1..], true),
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert!(!ChatTemplate::Llama3.render(&msgs[1..], false).starts_with("<|begin_of_text|>"));
    }

    #[test]
    fn key_comparison_is_exact() {
        assert!(constant_time_eq(b"Bearer abc", b"Bearer abc"));
        assert!(!constant_time_eq(b"Bearer abd", b"Bearer abc"));
        assert!(!constant_time_eq(b"Bearer ab", b"Bearer abc"));
    }

    #[test]
    fn replies_are_single_line_and_round_trip() {
        let value = obj(vec![
            ("text", s("line\nbreak \"quoted\" \\ tab\t")),
            ("nested", arr(vec![obj(vec![("k", num(1.0))])])),
        ]);
        let line = value.stringify(0).expect("stringifies");
        assert!(!line.contains('\n'), "SSE frames must stay on one line: {line}");
        assert_eq!(Json::parse(&line).expect("parses back"), value);
    }

    #[test]
    fn refuses_foreign_hosts_origins_and_media_types() {
        let base = cfg(None, None);
        assert!(exchange(&get("/health", "evil.example"), &base).0.contains(" 403 "));
        let with_origin = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.example\r\n\r\n";
        assert!(exchange(with_origin, &base).0.contains(" 403 "));
        let wrong_type = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}";
        assert!(exchange(wrong_type, &base).0.contains(" 415 "));
    }

    #[test]
    fn health_and_models_answer_on_loopback() {
        let base = cfg(None, None);
        let (status, body) = exchange(&get("/health", "127.0.0.1:8080"), &base);
        assert!(status.contains(" 200 "), "{status}");
        let json = Json::parse(&body).expect("health is JSON");
        assert_eq!(json.get("status").and_then(|v| v.as_str()), Some("ok"));
        let (_, models) = exchange(&get("/v1/models", "localhost:8080"), &base);
        assert!(models.contains("\"tiny\""), "{models}");
    }

    #[test]
    fn api_key_is_required_when_set_except_for_health() {
        let keyed = cfg(None, Some("s3cret"));
        assert!(exchange(&get("/health", "127.0.0.1"), &keyed).0.contains(" 200 "));
        assert!(exchange(&get("/v1/models", "127.0.0.1"), &keyed).0.contains(" 401 "));
        let ok = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer s3cret\r\n\r\n";
        assert!(exchange(ok, &keyed).0.contains(" 200 "));
    }

    #[test]
    fn completions_answer_with_usage() {
        let body = "{\"prompt\":\"The capital\",\"max_tokens\":4,\"temperature\":0}";
        let (status, reply) = exchange(&post("/v1/completions", "127.0.0.1", body), &cfg(None, None));
        assert!(status.contains(" 200 "), "{status} {reply}");
        let json = Json::parse(&reply).expect("reply is JSON");
        let completion = json
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_usize())
            .unwrap_or(99);
        assert!(completion <= 4, "max_tokens was 4, got {completion}");
        let text = json
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|c| c.first())
            .and_then(|c| c.get("text"))
            .and_then(|t| t.as_str());
        assert!(text.is_some(), "{reply}");
    }

    #[test]
    fn chat_refuses_without_a_template_and_renders_with_one() {
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":3,\"temperature\":0}";
        let (status, reply) = exchange(&post("/v1/chat/completions", "127.0.0.1", body), &cfg(None, None));
        assert!(status.contains(" 400 ") && reply.contains("chat template"), "{status} {reply}");
        let (status, reply) = exchange(
            &post("/v1/chat/completions", "127.0.0.1", body),
            &cfg(Some(ChatTemplate::ChatMl), None),
        );
        assert!(status.contains(" 200 "), "{status} {reply}");
        let json = Json::parse(&reply).expect("reply is JSON");
        let message = json
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|c| c.first())
            .and_then(|c| c.get("message"))
            .expect("assistant message");
        assert_eq!(message.get("role").and_then(|v| v.as_str()), Some("assistant"));
    }

    #[test]
    fn streams_server_sent_events_and_ends_with_done() {
        let body = "{\"prompt\":\"The capital\",\"max_tokens\":3,\"stream\":true,\"temperature\":0}";
        let (status, reply) = exchange(&post("/v1/completions", "127.0.0.1", body), &cfg(None, None));
        assert!(status.contains(" 200 "), "{status}");
        assert!(reply.ends_with("data: [DONE]\n\n"), "{reply:?}");
        let frames: Vec<&str> = reply.split("\n\n").filter_map(|f| f.strip_prefix("data: ")).collect();
        assert_eq!(frames.last(), Some(&"[DONE]"));
        for frame in &frames[..frames.len() - 1] {
            Json::parse(frame).expect("each frame is JSON");
        }
    }

    #[test]
    fn rejects_bad_parameters_before_generating() {
        let base = cfg(None, None);
        let cases = [
            "{\"prompt\":\"a\",\"temperature\":5}",
            "{\"prompt\":\"a\",\"max_tokens\":100000}",
            "{\"prompt\":\"a\",\"top_k\":2.5}",
            "[1,2]",
        ];
        for body in cases {
            let (status, reply) = exchange(&post("/v1/completions", "127.0.0.1", body), &base);
            assert!(status.contains(" 400 "), "{body} -> {status} {reply}");
        }
    }
}
