//! `llz run --multi-agent N`: N agents over one copy of the model, taking turns
//! on one task.
//!
//! Agent 1 leads. It plans the task and writes directions for the others, one
//! line each. Agents 2..N carry out their parts and report back. After each
//! round the lead reads the reports and directs the next round; after the last
//! round it writes the answer. Every agent keeps its own conversation in its own
//! KV cache, so a worker's second round builds on its first, and the lead's
//! review sees every report.
//!
//! The weights are loaded once and shared. An agent costs only its runner state,
//! and `check_budget` caps the total at `AGENT_BUDGET_BYTES`. Turns run one after
//! another on the shared thread pool, so one agent generates at a time.

use crate::model::{effective_ctx, runner_bytes, Config, GenParams, Runner, Stats};
use crate::serve::{single_token, ChatTemplate};
use crate::tokenizer::{Tokenizer, Utf8Stream};

/// What the agents' state may take beyond the one copy of the model.
pub const AGENT_BUDGET_BYTES: usize = 700_000_000;
pub const MAX_AGENTS: usize = 16;
pub const MAX_ROUNDS: usize = 8;

/// How one run is laid out. `agent_tokens` bounds each plan, report and review;
/// `answer_tokens` bounds the final answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub agents: usize,
    pub rounds: usize,
    pub agent_tokens: usize,
    pub answer_tokens: usize,
}

impl Shape {
    /// Refuses a shape the run cannot do, before any model is loaded.
    pub fn validate(&self) -> Result<(), String> {
        if !(2..=MAX_AGENTS).contains(&self.agents) {
            return Err(format!("--multi-agent takes 2 to {MAX_AGENTS} agents, not {}", self.agents));
        }
        if !(1..=MAX_ROUNDS).contains(&self.rounds) {
            return Err(format!("--agent-rounds takes 1 to {MAX_ROUNDS}, not {}", self.rounds));
        }
        if self.agent_tokens == 0 || self.answer_tokens == 0 {
            return Err("--agent-tokens and -n must each be at least 1".to_string());
        }
        Ok(())
    }
}

/// How turns are written when the model has a chat template: as user messages in
/// it. `no_thinking` closes an empty thinking block on each assistant turn, which
/// is what the template does for `enable_thinking = false`. Without it a
/// hybrid-thinking model spends a turn's few tokens on its reasoning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dialect {
    pub template: ChatTemplate,
    pub no_thinking: bool,
}

/// What a turn is for. Rounds count from 1, and the plan comes before round 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Plan,
    Work(usize),
    Review(usize),
    Answer,
}

impl Phase {
    pub fn label(self) -> String {
        match self {
            Phase::Plan => "plan".to_string(),
            Phase::Work(r) => format!("work round {r}"),
            Phase::Review(r) => format!("review after round {r}"),
            Phase::Answer => "answer".to_string(),
        }
    }
}

/// What a run reports as it goes. `agent` indexes the runners, so 0 is the lead.
pub enum Event<'a> {
    Start { agent: usize, phase: Phase, prompt_tokens: usize },
    Piece { phase: Phase, text: &'a str },
    Done { agent: usize, phase: Phase, stats: Stats },
}

/// The bytes `agents` runners add over one copy of the weights, at `n_ctx` each.
pub fn extra_bytes(cfg: &Config, threads: usize, n_ctx: usize, agents: usize, kv_iquf: bool) -> usize {
    agents * runner_bytes(cfg, threads, n_ctx, kv_iquf)
}

/// Refuses a run whose agents would take more than `AGENT_BUDGET_BYTES` beyond
/// the model. The refusal names the largest `--ctx` that fits this many agents,
/// and the most agents that fit at the requested context.
pub fn check_budget(cfg: &Config, threads: usize, n_ctx: usize, agents: usize, kv_iquf: bool) -> Result<usize, String> {
    let total = extra_bytes(cfg, threads, n_ctx, agents, kv_iquf);
    if total <= AGENT_BUDGET_BYTES {
        return Ok(total);
    }
    let ctx = effective_ctx(cfg, n_ctx);
    let fits = |c: usize| extra_bytes(cfg, threads, c, agents, kv_iquf) <= AGENT_BUDGET_BYTES;
    // Bytes grow with the context, so the largest one that fits is a binary search.
    let (mut lo, mut hi) = (0usize, ctx);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let most = AGENT_BUDGET_BYTES / runner_bytes(cfg, threads, ctx, kv_iquf).max(1);
    let most = format!("{most} {}", if most == 1 { "agent" } else { "agents" });
    let fix = if lo == 0 {
        format!("not even a 1-token context fits {agents} agents, so use at most {most} at --ctx {ctx}")
    } else {
        format!("use --ctx {lo} or less for {agents} agents, or at most {most} at --ctx {ctx}")
    };
    let quant = if kv_iquf { "" } else { ", or --kv-iquf for a smaller cache" };
    Err(format!(
        "{agents} agents at --ctx {ctx} need {:.0} MB beyond the model, over the {:.0} MB budget; {fix}{quant}",
        total as f64 / 1e6,
        AGENT_BUDGET_BYTES as f64 / 1e6,
    ))
}

/// Refuses a run whose contexts could overflow. It counts the worst case: the
/// task once, every template, and every direction and report at its full budget.
pub fn check_context(
    tok: &Tokenizer,
    dialect: Option<Dialect>,
    task: &str,
    shape: &Shape,
    n_ctx: usize,
) -> Result<(), String> {
    let (n, r, a, f) = (shape.agents, shape.rounds, shape.agent_tokens, shape.answer_tokens);
    let tokens = |text: &str| {
        let mut ids = Vec::new();
        tok.encode(text, &mut ids);
        ids.len()
    };
    let task_t = tokens(task);
    // The longest template with its values left blank, wrapped as a turn would be.
    let template = [
        plan_prompt(n, ""),
        work_prompt(2, n, 1, "", ""),
        work_prompt(2, n, 2, "", ""),
        review_prompt(""),
        answer_prompt(""),
    ]
    .iter()
    .map(|t| tokens(&segment(dialect, true, t)))
    .max()
    .unwrap_or(0);
    let label = tokens(&report(n, ""));
    // The lead holds the task once, a template per turn, its `r` sets of directions
    // and the `r` rounds of reports, then its answer.
    let lead = task_t + (r + 1) * template + r * a + r * (n - 1) * (a + label) + f;
    // A worker holds the task once, then per round a template, the directions and its work.
    let worker = task_t + r * (template + 2 * a);
    let need = lead.max(worker);
    if need < n_ctx {
        Ok(())
    } else {
        Err(format!(
            "the run may need {need} tokens of context per agent, and --ctx is {n_ctx}; raise --ctx to at least {}, or lower -n, --agent-tokens or --agent-rounds",
            need + 1
        ))
    }
}

/// Runs `task` over `runners`, one per agent with `runners[0]` leading, and
/// returns the lead's final answer. With a `dialect` the turns are user messages
/// in the model's chat template, and each answer ends at its end-of-turn token.
/// Without one they are raw text. `on_event` sees each turn as it happens.
pub fn run(
    runners: &mut [Runner],
    tok: &Tokenizer,
    task: &str,
    shape: &Shape,
    params: &GenParams,
    dialect: Option<Dialect>,
    on_event: &mut dyn FnMut(Event),
) -> Result<String, String> {
    shape.validate()?;
    if runners.len() != shape.agents {
        return Err(format!("{} runners for {} agents", runners.len(), shape.agents));
    }
    let n = shape.agents;
    let session = Session {
        tok,
        params,
        dialect,
        stop: dialect.and_then(|d| single_token(tok, d.template.turn_end())),
    };
    let (lead, workers) = runners.split_first_mut().expect("validated: at least two agents");

    let mut directions = session.turn(lead, &plan_prompt(n, task), 0, Phase::Plan, shape.agent_tokens, on_event)?;
    let mut answer = String::new();
    for round in 1..=shape.rounds {
        let mut reports = String::new();
        for (k, worker) in workers.iter_mut().enumerate() {
            let index = k + 1;
            let prompt = work_prompt(index + 1, n, round, task, &directions);
            let phase = Phase::Work(round);
            let text = session.turn(worker, &prompt, index, phase, shape.agent_tokens, on_event)?;
            reports.push_str(&report(index + 1, &text));
        }
        if round < shape.rounds {
            let prompt = review_prompt(&reports);
            let phase = Phase::Review(round);
            directions = session.turn(lead, &prompt, 0, phase, shape.agent_tokens, on_event)?;
        } else {
            let prompt = answer_prompt(&reports);
            answer = session.turn(lead, &prompt, 0, Phase::Answer, shape.answer_tokens, on_event)?;
        }
    }
    Ok(answer)
}

/// What every turn of one run shares.
struct Session<'a> {
    tok: &'a Tokenizer,
    params: &'a GenParams,
    dialect: Option<Dialect>,
    /// The token that closes an assistant turn. Generation stops on it.
    stop: Option<u32>,
}

impl Session<'_> {
    /// One turn: `prompt` is appended to the agent's conversation, and up to
    /// `max_tokens` come back. The text is returned, and also reported as it arrives.
    fn turn(
        &self,
        runner: &mut Runner,
        prompt: &str,
        agent: usize,
        phase: Phase,
        max_tokens: usize,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<String, String> {
        let continuing = runner.pos > 0;
        let mut ids = Vec::new();
        self.tok.encode(&segment(self.dialect, continuing, prompt), &mut ids);
        // Only the first segment of a conversation starts with BOS.
        if continuing && self.tok.add_bos && ids.first() == Some(&self.tok.bos) {
            ids.remove(0);
        }
        // The prompt must leave room for at least one generated token.
        if runner.pos + ids.len() >= runner.n_ctx {
            return Err(format!(
                "agent {} has {} of {} context tokens used and this turn needs {} more; raise --ctx",
                agent + 1,
                runner.pos,
                runner.n_ctx,
                ids.len()
            ));
        }
        on_event(Event::Start { agent, phase, prompt_tokens: ids.len() });
        let turn_params = GenParams { max_tokens, ..*self.params };
        let (stop, tok) = (self.stop, self.tok);
        let mut text = String::new();
        let mut utf8 = Utf8Stream::default();
        let (_, stats) = runner.continue_until(&ids, &turn_params, |id| Some(id) == stop, |id| {
            let piece = utf8.push(&tok.decode_bytes(&[id], false));
            if !piece.is_empty() {
                on_event(Event::Piece { phase, text: &piece });
            }
            text.push_str(&piece);
        });
        let tail = utf8.finish();
        if !tail.is_empty() {
            on_event(Event::Piece { phase, text: &tail });
        }
        text.push_str(&tail);
        on_event(Event::Done { agent, phase, stats });
        Ok(text)
    }
}

/// The text one turn adds to a conversation. With a dialect it is a user message
/// in the chat template, and the assistant turn it opens may begin with the empty
/// thinking block. A conversation that continues first closes the assistant
/// message it was in, because generation stopped before writing that marker.
/// Without a dialect it is the prompt itself.
pub(crate) fn segment(dialect: Option<Dialect>, continuing: bool, prompt: &str) -> String {
    match dialect {
        Some(d) => {
            let close = if continuing { d.template.closing() } else { "" };
            let think = if d.no_thinking { "<think>\n\n</think>\n\n" } else { "" };
            let user = d.template.render(&[("user".to_string(), prompt.to_string())], false);
            format!("{close}{user}{think}")
        }
        None => prompt.to_string(),
    }
}

// The prompts. Values go in through `format!`, which copies them and never
// rescans them, so a report that quotes a placeholder is passed on as written.

fn plan_prompt(n: usize, task: &str) -> String {
    format!(
        "You are agent 1 of {n}, the lead. Split the task for agents 2 to {n}. \
         Write one line per agent, \"Agent K: what to do\".\n\n\
         Task:\n{task}\n\nDirections:\n"
    )
}

/// A worker's turn. Round 1 carries the task. Later rounds carry only the new
/// directions, because the worker still holds the task in its own conversation.
fn work_prompt(k: usize, n: usize, round: usize, task: &str, directions: &str) -> String {
    if round == 1 {
        format!(
            "You are agent {k} of {n}. The lead's directions:\n{directions}\n\n\
             Task:\n{task}\n\nDo the part for agent {k}. Be brief.\n\nYour work:\n"
        )
    } else {
        format!(
            "New directions from the lead:\n{directions}\n\n\
             Revise your part for agent {k}. Be brief.\n\nYour work:\n"
        )
    }
}

fn review_prompt(reports: &str) -> String {
    format!(
        "Reports from the other agents:\n\n{reports}\
         Review them. Give the next directions, one line per agent, \"Agent K: what to do\".\n\n\
         Directions:\n"
    )
}

fn answer_prompt(reports: &str) -> String {
    format!(
        "Reports from the other agents:\n\n{reports}\
         Write the final answer to the task.\n\nFinal answer:\n"
    )
}

fn report(k: usize, text: &str) -> String {
    format!("Report from agent {k}:\n{}\n\n", text.trim())
}
