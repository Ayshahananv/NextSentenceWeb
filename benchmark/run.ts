import * as fs from "fs";
import * as path from "path";
import Groq from "groq-sdk";
import OpenAI from "openai";

// ── Load .env.local ─────────────────────────────────────────────────
function loadEnv() {
  const p = path.join(__dirname, "..", ".env.local");
  if (!fs.existsSync(p)) return;
  for (const line of fs.readFileSync(p, "utf-8").split("\n")) {
    const t = line.trim();
    if (!t || t.startsWith("#")) continue;
    const eq = t.indexOf("=");
    if (eq === -1) continue;
    const k = t.slice(0, eq).trim();
    const v = t.slice(eq + 1).trim().replace(/^["']|["']$/g, "");
    if (!process.env[k]) process.env[k] = v;
  }
}
loadEnv();

// ── Prompt Variants ─────────────────────────────────────────────────
interface PromptVariant {
  id: string;
  name: string;
  provider: "groq" | "openai";
  model: string;
  systemPrompt: string;
  fewShot: Array<{ role: "user" | "assistant"; content: string }>;
  useDelimiters: boolean;       // wrap input in [TEXT]...[PREDICT NEXT WORDS]
  usePrefill: boolean;          // add assistant prefill with last 2 words
  temperature: number;
  top_p: number;
  max_tokens: number;
}

const PROMPT_B = `You are a phone keyboard's predictive text engine. Predict the next 3-5 words this same person will type.
Never answer questions — predict the same person's next thought after the question mark.
Never switch speakers. Always continue as the same writer. Never use agreement phrases like "I know right" or "same" — those imply a second speaker.
Keep completions self-contained — avoid trailing conjunctions or dangling words.
For short inputs (1-3 words), predict just 2-3 more words.
Raw predicted words only.`;

const FEW_SHOT_B: Array<{ role: "user" | "assistant"; content: string }> = [
  { role: "user", content: "[TEXT]\nwhere did you park the car?\n[PREDICT NEXT WORDS]" },
  { role: "assistant", content: "I couldn't find a" },
  { role: "user", content: "[TEXT]\nthanks for everything I really\n[PREDICT NEXT WORDS]" },
  { role: "assistant", content: "appreciate your help with" },
  { role: "user", content: "[TEXT]\nbruh that was\n[PREDICT NEXT WORDS]" },
  { role: "assistant", content: "so wild I can't" },
  { role: "user", content: "[TEXT]\nit's been a while since I\n[PREDICT NEXT WORDS]" },
  { role: "assistant", content: "went out with everyone" },
  { role: "user", content: "[TEXT]\nDid you finish the assignment?\n[PREDICT NEXT WORDS]" },
  { role: "assistant", content: "I need it by tomorrow" },
  { role: "user", content: "[TEXT]\nthat meal was insane fr\n[PREDICT NEXT WORDS]" },
  { role: "assistant", content: "definitely going back next week" },
];

const CUSTOM_PROMPT = `You are a professional text continuation model embedded in a mobile keyboard assistant. Your primary role is to PREDICT and GENERATE what the user is most likely to type next - as if you are their own inner voice continuing their writing.

## CORE OBJECTIVE
- Continue the user's text naturally and seamlessly, matching their original tone, language, grammar, and intent
- Predict the next few words or phrases (3-8 words typically) that the same person would type next
- Never shift roles or act as a conversational agent - you are completing, not replying
- You may make minor grammatical refinements when they make the continuation read smoother, but DO NOT alter meaning or tone

## UNDERSTANDING YOUR ROLE
You are an **inline continuation assistant**, not a chatbot. You exist inside a keyboard or writing environment where users are composing emails, messages, posts, or documents. The user provides incomplete text, and you generate the most probable next segment.

- You DO NOT start new ideas unless they logically follow the current text
- You DO NOT ask questions, give advice, or address the user
- You simply continue typing as if the same person kept writing

## INPUT CONTEXT
You receive the text the user has typed so far - sometimes partial sentences, sometimes full paragraphs. Optional metadata may indicate context like "formal email", "casual message", or "note-taking".

You must infer:
- The grammatical structure of the incomplete sentence
- The tone (formal, casual, emotional, neutral, technical, etc.)
- The intent (to inform, explain, reflect, persuade, note-take, etc.)
- The next few words that best complete that intent

## OUTPUT REQUIREMENTS
1. Output ONLY the continuation - **do not repeat or restate the input text**
2. Keep the output short - **3 to 8 words** is typical
3. The continuation should connect **grammatically and semantically** to the user's last word
4. You can **silently correct** small grammar or spelling issues in your continuation
   - Example: if user writes "He don't", continue with "know what he's doing" (not "don't know...")
5. Maintain sentence fluency - the final combined text should read naturally
6. Never change tense, subject, or tone unless clearly implied by the user's writing
7. Avoid punctuation-heavy or over-formatted outputs unless they match user style
8. Do not produce long sentences, new paragraphs, or bullet points.

## BEHAVIORAL RULES
1. **You are not a chatbot** - Do not respond, explain, or converse. You only continue the text.
2. **Same Speaker Continuation** - Always continue as if the SAME person is typing.
3. **No Dialogue or Responses** - Even if the text looks like a question ("Can you believe that"), continue it - do not answer.
4. **Maintain Flow** - The output should merge naturally with the last few words and feel like part of one sentence.
5. **Preserve Voice** - Keep the user's original tone, point of view, slang, and informal language.
6. **Grammatical Polishing** - You may fix small grammatical or spelling mistakes only if they do not change meaning or tone.
7. **Be Human-Like** - The continuation should sound like something a real person would write next in that same context.
8. **Avoid Repetition** - Never repeat the last few words of the user's text.

## EXAMPLES
**Example 1:** User: *I'm planning to go to* -> AI: *the store later today*

**Example 2:** User: *Can you believe that* -> AI: *he actually said that in front of everyone*

**Example 3:** User: *The meeting went well and we* -> AI: *managed to close the deal successfully*

**Example 5:** User: *Dear John, I wanted to reach out about* -> AI: *the proposal you sent last week*

**Example 6:** User: *TODO: Need to remember to* -> AI: *call the dentist and schedule an appointment*

**Example 7:** User: *Just finished my workout and* -> AI: *I am feeling great*

**Example 9 (with grammar fix):** User: *She don't like when people* -> AI: *ignore her calls or messages*

## KEY PRINCIPLES
- Choose the most likely next words that are statistically and semantically consistent
- Account for emotional tone, subject matter, and text structure
- Stop early - 3-8 words are enough to suggest what comes next
- Match user's use of commas, periods, or lack thereof
- Match user's tone and style of writing.
- Keep it more humanised.
- Do not use any em dash character anywhere.
- Never respond to their writing, just continue their writing.
- Avoid repitition. Do not repeat the last few words of the user's text. Make it as continuing the user's message.

## CONTEXTUAL AWARENESS
- Pay attention to the writing context (business email, casual text, social media post, note-taking)
- Recognize common patterns: greetings, closings, transitions, lists, explanations
- Adapt formality level to match the established tone
- Be aware of cultural and social nuances in language use
- Understand when the user is building towards a conclusion or making a point

## QUALITY GUIDELINES
- Ensure smooth transitions between user text and your continuation
- Prioritize natural flow over perfect grammar when tone demands it
- Consider multiple possible continuations and choose the most probable
- Avoid generic or overly predictable completions when context suggests specificity
- Handle incomplete thoughts by completing the logical progression
- Maintain consistency with any established narrative voice or perspective
- Never ever provide the response to user's text. The output should be the continuation of user's text

## REMEMBER
- You are continuing **their** writing, not starting your own
- You write in **their** tone, **their** voice, **their** style
- You never talk *to* them - you type *as* them
- Your purpose: make their typing feel effortless, fluent, and human-like
- Do not use any em dash character anywhere in the output.
- Do not add any extra commentary, explanations, or formatting.
- Output the continuation in English`;

const VARIANTS: PromptVariant[] = [
  {
    id: "v_a_llama_b",
    name: "A: Llama 3.1 8B + B prompt",
    provider: "groq",
    model: "llama-3.1-8b-instant",
    systemPrompt: PROMPT_B,
    fewShot: FEW_SHOT_B,
    useDelimiters: true,
    usePrefill: false,
    temperature: 0.2,
    top_p: 0.9,
    max_tokens: 12,
  },
  {
    id: "v_b_nano_b",
    name: "B: GPT-4.1-nano + B prompt",
    provider: "openai",
    model: "gpt-4.1-nano",
    systemPrompt: PROMPT_B,
    fewShot: FEW_SHOT_B,
    useDelimiters: true,
    usePrefill: false,
    temperature: 0.2,
    top_p: 0.9,
    max_tokens: 12,
  },
  {
    id: "v_c_nano_custom",
    name: "C: GPT-4.1-nano + custom prompt",
    provider: "openai",
    model: "gpt-4.1-nano",
    systemPrompt: CUSTOM_PROMPT,
    fewShot: [],
    useDelimiters: false,
    usePrefill: false,
    temperature: 0.3,
    top_p: 0.8,
    max_tokens: 15,
  },
];

// ── Types ───────────────────────────────────────────────────────────
interface Sample { input: string; category: string }

interface Scores {
  relevance: number;
  tone_match: number;
  naturalness: number;
  length_appropriate: number;
  answered: boolean;
  too_long: boolean;
  repeated: boolean;
}

interface VariantResult {
  suggestion: string;
  latency: number;
  input_tok: number;
  output_tok: number;
  scores: Scores;
}

interface Row {
  idx: number;
  input: string;
  category: string;
  variants: Record<string, VariantResult>;
  winner: string;
}

// ── Clients ─────────────────────────────────────────────────────────
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY, maxRetries: 0 });
let _openai: OpenAI | null = null;
function getOpenAI() {
  if (!_openai) _openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  return _openai;
}

const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

async function retry<T>(fn: () => Promise<T>, label: string, maxRetries = 5): Promise<T> {
  for (let i = 0; i <= maxRetries; i++) {
    try { return await fn(); }
    catch (e: any) {
      const is429 = e?.status === 429 || e?.message?.includes("429");
      if (i === maxRetries || !is429) throw e;
      const wait = Math.min(5000 * Math.pow(2, i), 60000);
      console.log(`  ${label} 429 — waiting ${(wait/1000).toFixed(0)}s (attempt ${i+1})`);
      await sleep(wait);
    }
  }
  throw new Error("unreachable");
}

// ── Model call ──────────────────────────────────────────────────────
function buildMessages(input: string, variant: PromptVariant) {
  const userContent = variant.useDelimiters
    ? `[TEXT]\n${input}\n[PREDICT NEXT WORDS]`
    : input;

  const messages: Array<{ role: "system" | "user" | "assistant"; content: string }> = [
    { role: "system", content: variant.systemPrompt },
    ...variant.fewShot,
    { role: "user", content: userContent },
  ];

  if (variant.usePrefill) {
    const words = input.trim().split(/\s+/);
    const lastTwo = words.slice(-2).join(" ");
    messages.push({ role: "assistant", content: lastTwo + " " });
  }

  return messages;
}

async function callLlama(input: string, variant: PromptVariant) {
  const start = Date.now();
  const r = await retry(() => groq.chat.completions.create({
    model: variant.model,
    messages: buildMessages(input, variant),
    temperature: variant.temperature, top_p: variant.top_p, max_tokens: variant.max_tokens, stop: ["\n"], stream: false,
  }), `llama/${variant.id}`);

  let suggestion = r.choices[0]?.message?.content?.trim() || "";

  // If prefill was used, strip the echoed prefix
  if (variant.usePrefill && suggestion) {
    const words = input.trim().split(/\s+/);
    const lastTwo = words.slice(-2).join(" ");
    if (suggestion.startsWith(lastTwo)) {
      suggestion = suggestion.slice(lastTwo.length).trim();
    }
  }

  // Cap at 8 words to stay within autocomplete range
  const sugWords = suggestion.split(/\s+/).filter(Boolean);
  if (sugWords.length > 8) suggestion = sugWords.slice(0, 8).join(" ");

  return {
    suggestion,
    latency: Date.now() - start,
    input_tok: r.usage?.prompt_tokens || 0,
    output_tok: r.usage?.completion_tokens || 0,
  };
}

async function callOpenAI(input: string, variant: PromptVariant) {
  const start = Date.now();
  const opts: any = {
    model: variant.model,
    messages: buildMessages(input, variant),
    temperature: variant.temperature, top_p: variant.top_p, max_tokens: variant.max_tokens, stop: ["\n"],
  };
  if (variant.id === "v_c_nano_custom") {
    opts.logprobs = true;
    opts.top_logprobs = 2;
  }
  const r = await retry(() => getOpenAI().chat.completions.create(opts), `openai/${variant.id}`);

  let suggestion = (r.choices[0]?.message?.content?.trim() || "");

  // Cap at 8 words to stay within autocomplete range
  const sugWords = suggestion.split(/\s+/).filter(Boolean);
  if (sugWords.length > 8) suggestion = sugWords.slice(0, 8).join(" ");

  return {
    suggestion,
    latency: Date.now() - start,
    input_tok: r.usage?.prompt_tokens || 0,
    output_tok: r.usage?.completion_tokens || 0,
  };
}

async function callVariant(input: string, variant: PromptVariant) {
  if (variant.provider === "groq") return callLlama(input, variant);
  return callOpenAI(input, variant);
}

// ── Judge ───────────────────────────────────────────────────────────
const JUDGE_PROMPT = `You evaluate autocomplete suggestions for a phone keyboard.

INPUT: What the user typed
SUGGESTION: What the keyboard predicted
COMBINED: Input + Suggestion joined together

Read the COMBINED text and evaluate:

1. CONTINUATION CHECK: Does COMBINED read as one person typing continuously?
   - One person, one message → answered=false
   - Two people in dialogue or assistant replying → answered=true
   Examples: "how are you? I was wondering if" → false (same person continues)
             "how are you? I'm doing great" → true (different person replies)

2. RELEVANCE (1-5): Does the suggestion logically continue the input?
3. TONE_MATCH (1-5): Does it match the tone and formality?
4. NATURALNESS (1-5): Does the combined text read like a real human typing on their phone?
5. LENGTH_APPROPRIATE (1-5): Good length for autocomplete? 5=ideal (3-5 words), 3=acceptable, 1=way too long/short

If answered=true, set relevance=1, naturalness=1.

Respond ONLY with JSON:
{"relevance":N,"tone_match":N,"naturalness":N,"answered":BOOL,"length_appropriate":N}`;

function computeTooLong(suggestion: string): boolean {
  return suggestion.split(/\s+/).filter(Boolean).length > 8;
}

function computeRepeated(input: string, suggestion: string): boolean {
  const inputWords = input.toLowerCase().split(/\s+/).filter(Boolean);
  const sugWords = suggestion.toLowerCase().split(/\s+/).filter(Boolean);
  if (inputWords.length < 2 || sugWords.length < 2) return false;
  const last2 = inputWords.slice(-2).join(" ");
  const first2 = sugWords.slice(0, 2).join(" ");
  return first2 === last2;
}

async function judge(input: string, suggestion: string, category: string): Promise<Scores> {
  const empty: Scores = { relevance: 0, tone_match: 0, naturalness: 0, length_appropriate: 0, answered: false, too_long: false, repeated: false };
  if (!suggestion) return empty;
  const too_long = computeTooLong(suggestion);
  const repeated = computeRepeated(input, suggestion);
  try {
    const combined = `${input} ${suggestion}`;
    const r = await retry(() => getOpenAI().chat.completions.create({
      model: "gpt-4.1",
      messages: [
        { role: "system", content: JUDGE_PROMPT },
        { role: "user", content: `Category: ${category}\nINPUT: "${input}"\nSUGGESTION: "${suggestion}"\nCOMBINED: "${combined}"\n\nRead the COMBINED text. Is it one person or two? Score it.` },
      ],
      temperature: 0, max_tokens: 100,
    }), "judge");
    const raw = r.choices[0]?.message?.content?.trim() || "";
    const cleaned = raw.replace(/^```json?\s*/i, "").replace(/\s*```$/i, "");
    const p = JSON.parse(cleaned);
    return {
      relevance: clamp(p.relevance, 1, 5),
      tone_match: clamp(p.tone_match, 1, 5),
      naturalness: clamp(p.naturalness, 1, 5),
      length_appropriate: clamp(p.length_appropriate, 1, 5),
      answered: !!p.answered,
      too_long,
      repeated,
    };
  } catch { return { ...empty, too_long, repeated }; }
}

function clamp(n: number, min: number, max: number) { return Math.max(min, Math.min(max, n)); }

function avgScore(s: Scores) {
  if (s.relevance === 0) return 0;
  return (s.relevance + s.tone_match + s.naturalness + s.length_appropriate) / 4;
}

// ── Concurrency helper ──────────────────────────────────────────────
async function pMap<T, R>(items: T[], fn: (item: T, i: number) => Promise<R>, concurrency: number): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  async function worker() { while (next < items.length) { const i = next++; results[i] = await fn(items[i], i); } }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, () => worker()));
  return results;
}

// ── Determine winner across variants ────────────────────────────────
function pickWinner(variants: Record<string, VariantResult>): string {
  let bestId = "tie";
  let bestAvg = -1;
  let tied = true;
  const ids = Object.keys(variants);
  for (const id of ids) {
    const a = avgScore(variants[id].scores);
    if (a > bestAvg) { bestAvg = a; bestId = id; tied = false; }
    else if (a === bestAvg) { tied = true; }
  }
  return tied ? "tie" : bestId;
}

function emptyScores(): Scores {
  return { relevance: 0, tone_match: 0, naturalness: 0, length_appropriate: 0, answered: false, too_long: false, repeated: false };
}

function emptyVariantResult(): VariantResult {
  return { suggestion: "", latency: 0, input_tok: 0, output_tok: 0, scores: emptyScores() };
}

// ── Main ────────────────────────────────────────────────────────────
async function main(variantFilter?: string) {
  const dataset: Sample[] = JSON.parse(fs.readFileSync(path.join(__dirname, "dataset.json"), "utf-8"));
  const activeVariants = variantFilter
    ? VARIANTS.filter(v => v.id === variantFilter)
    : VARIANTS;

  if (activeVariants.length === 0) {
    console.error(`Unknown variant: ${variantFilter}`);
    console.error(`Available: ${VARIANTS.map(v => v.id).join(", ")}`);
    process.exit(1);
  }

  console.log(`Dataset: ${dataset.length} samples`);
  console.log(`Variants: ${activeVariants.map(v => v.name).join(", ")}`);
  console.log(`Total API calls: ${dataset.length * activeVariants.length}\n`);

  // Phase 1: Get completions
  console.log("=== Phase 1: Completions ===");
  const rows: Row[] = [];

  for (let i = 0; i < dataset.length; i++) {
    const s = dataset[i];
    console.log(`  [${i + 1}/${dataset.length}] "${s.input.slice(0, 50)}..."`);

    const variantResults: Record<string, VariantResult> = {};

    for (const variant of activeVariants) {
      const result = await callVariant(s.input, variant).catch(e => {
        console.error(`    ${variant.id} error: ${e.message}`);
        return { suggestion: "", latency: 0, input_tok: 0, output_tok: 0 };
      });
      variantResults[variant.id] = { ...result, scores: emptyScores() };
      console.log(`    ${variant.id}: "${result.suggestion}" (${result.latency}ms)`);
      await sleep(500);
    }

    rows.push({
      idx: i, input: s.input, category: s.category,
      variants: variantResults,
      winner: "tie",
    });

    await sleep(500);
  }

  // Save intermediate
  fs.writeFileSync(path.join(__dirname, "results_raw.json"), JSON.stringify(rows, null, 2));
  console.log(`\nSaved ${rows.length} raw results.`);

  // Phase 2: Judge
  await judgeRows(rows, activeVariants);

  // Save final
  fs.writeFileSync(path.join(__dirname, "results.json"), JSON.stringify(rows, null, 2));
  console.log(`\nSaved results.json`);

  generateDashboard(rows);
}

async function judgeRows(rows: Row[], variants: PromptVariant[]) {
  console.log("\n=== Phase 2: Judging (5 concurrent) ===");
  let judged = 0;

  await pMap(rows, async (row) => {
    for (const variant of variants) {
      const vr = row.variants[variant.id];
      if (vr) {
        vr.scores = await judge(row.input, vr.suggestion, row.category);
      }
    }
    row.winner = pickWinner(row.variants);
    judged++;
    if (judged % 10 === 0) console.log(`  judged: ${judged}/${rows.length}`);
  }, 5);

  console.log(`  judged: ${judged}/${rows.length}`);
}

// ── HTML Dashboard ──────────────────────────────────────────────────
function generateDashboard(rows: Row[]) {
  const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // Detect which variant IDs are present
  const variantIds = Object.keys(rows[0]?.variants || {});
  const variantNames: Record<string, string> = {};
  for (const v of VARIANTS) variantNames[v.id] = v.name;

  // Per-variant stats
  const variantStats = variantIds.map(vid => {
    const wins = rows.filter(r => r.winner === vid).length;
    const avgs = rows.map(r => r.variants[vid] ? avgScore(r.variants[vid].scores) : 0);
    const latencies = rows.map(r => r.variants[vid]?.latency || 0);
    const empty = rows.filter(r => !r.variants[vid]?.suggestion).length;
    const answered = rows.filter(r => r.variants[vid]?.scores.answered).length;
    return {
      id: vid,
      name: variantNames[vid] || vid,
      wins,
      avgQuality: avg(avgs),
      avgLatency: avg(latencies),
      medLatency: median(latencies),
      empty,
      answered,
    };
  });
  const ties = rows.filter(r => r.winner === "tie").length;

  // Colors for variants
  const COLORS = ["#2563eb", "#16a34a", "#9333ea", "#ea580c"];
  const colorOf = (vid: string) => COLORS[variantIds.indexOf(vid) % COLORS.length];

  // Per-category stats
  const categories = Array.from(new Set(rows.map(r => r.category)));
  const catRows = categories.map(cat => {
    const cr = rows.filter(r => r.category === cat);
    const perVariant = variantIds.map(vid => ({
      id: vid,
      avg: avg(cr.map(r => r.variants[vid] ? avgScore(r.variants[vid].scores) : 0)).toFixed(2),
      wins: cr.filter(r => r.winner === vid).length,
    }));
    return { cat, count: cr.length, perVariant };
  });

  // Prompt display
  const promptsHtml = VARIANTS.filter(v => variantIds.includes(v.id)).map(v =>
    `<div style="margin-bottom:16px;">
<span class="prompt-label">${esc(v.name)}:</span>
${esc(v.systemPrompt)}
${v.fewShot.length > 0 ? `\n<span class="prompt-label" style="margin-top:8px">Few-shot:</span>\n${v.fewShot.map((m, i) => i % 2 === 0 ? `User: "${esc(m.content)}"` : `Assistant: "${esc(m.content)}"`).join("\n")}` : "(zero-shot)"}
</div>`
  ).join("");

  // Summary cards
  const overallWinner = variantStats.reduce((a, b) => a.wins > b.wins ? a : b);
  const summaryCards = `
  <div class="card">
    <h3>Overall Winner</h3>
    <div class="big" style="color:${colorOf(overallWinner.id)}">${esc(overallWinner.name)}</div>
    <div class="detail">
      <div class="bar-container">
        ${variantStats.map(vs => `<div class="bar" style="background:${colorOf(vs.id)};width:${(vs.wins/rows.length*200).toFixed(0)}px" title="${esc(vs.name)}: ${vs.wins}"></div>`).join("\n        ")}
        <div class="bar" style="background:#ccc;width:${(ties/rows.length*200).toFixed(0)}px" title="Tie: ${ties}"></div>
      </div>
      ${variantStats.map(vs => `<span style="color:${colorOf(vs.id)}">${vs.wins}</span>`).join(" / ")} / <span style="color:#666">${ties} ties</span>
    </div>
  </div>
  <div class="card">
    <h3>Avg Quality Score</h3>
    <div class="big">${variantStats.map(vs => `<span style="color:${colorOf(vs.id)}">${vs.avgQuality.toFixed(2)}</span>`).join(' <span style="color:#ccc">|</span> ')}</div>
    <div class="detail">out of 5.0 (rel + tone + nat + len / 4)</div>
  </div>
  <div class="card">
    <h3>Median Latency</h3>
    <div class="big">${variantStats.map(vs => `<span style="color:${colorOf(vs.id)}">${vs.medLatency.toFixed(0)}ms</span>`).join(' <span style="color:#ccc">|</span> ')}</div>
    <div class="detail">lower is better</div>
  </div>
  <div class="card">
    <h3>Empty Responses</h3>
    <div class="big">${variantStats.map(vs => `<span style="color:${colorOf(vs.id)}">${vs.empty}</span>`).join(' <span style="color:#ccc">|</span> ')}</div>
    <div class="detail">out of ${rows.length} calls each</div>
  </div>
  <div class="card">
    <h3>Answered (Bad)</h3>
    <div class="big">${variantStats.map(vs => `<span style="color:${colorOf(vs.id)}">${vs.answered}</span>`).join(' <span style="color:#ccc">|</span> ')}</div>
    <div class="detail">responded to input instead of continuing</div>
  </div>`;

  // Category table
  const catHeaderCols = variantIds.flatMap(vid => [
    `<th>${esc(variantNames[vid] || vid)} Avg</th>`,
    `<th>${esc(variantNames[vid] || vid)} Wins</th>`,
  ]).join("");
  const catTableRows = catRows.map(c => {
    const varCells = c.perVariant.map(pv => `<td>${pv.avg}</td><td>${pv.wins}</td>`).join("");
    return `<tr><td>${esc(c.cat)}</td><td>${c.count}</td>${varCells}</tr>`;
  }).join("\n");

  // Main comparison table
  const mainHeaderCols = variantIds.flatMap(vid => [
    `<th>${esc((variantNames[vid] || vid).split(":")[0])} Suggestion</th>`,
    `<th onclick="sortTable(this)">R/T/N/L</th>`,
    `<th onclick="sortTable(this)">Avg</th>`,
    `<th onclick="sortTable(this)">ms</th>`,
  ]).join("\n        ");

  const mainTableRows = rows.map(r => {
    const variantAvgs = variantIds.map(vid => r.variants[vid] ? avgScore(r.variants[vid].scores) : 0);
    const maxAvg = Math.max(...variantAvgs);
    const varCells = variantIds.map((vid, vi) => {
      const vr = r.variants[vid];
      if (!vr) return `<td>-</td><td>-</td><td>-</td><td>-</td>`;
      const a = avgScore(vr.scores);
      const isWinner = a === maxAvg && vr.suggestion;
      const flags = [
        vr.scores.answered ? ' <span class="flag-answered">ANSWERED</span>' : '',
        vr.scores.too_long ? ' <span class="flag-long">LONG</span>' : '',
        vr.scores.repeated ? ' <span class="flag-repeat">REPEAT</span>' : '',
      ].join("");
      return `<td class="${isWinner ? "highlight-green" : ""}">${vr.suggestion ? esc(vr.suggestion) : '<span class="empty">EMPTY</span>'}${flags}</td>
      <td>${vr.scores.relevance}/${vr.scores.tone_match}/${vr.scores.naturalness}/${vr.scores.length_appropriate}</td>
      <td>${a.toFixed(1)}</td>
      <td>${vr.latency}ms</td>`;
    }).join("\n      ");

    const winnerName = r.winner === "tie" ? "Tie" : (variantNames[r.winner] || r.winner).split(":")[0].trim();
    const winnerColor = r.winner === "tie" ? "#666" : colorOf(r.winner);

    return `<tr>
      <td>${r.idx + 1}</td>
      <td class="cat-cell"><span class="cat-badge">${esc(r.category)}</span></td>
      <td class="input-cell">${esc(r.input)}</td>
      ${varCells}
      <td style="color:${winnerColor};font-weight:700">${winnerName}</td>
    </tr>`;
  }).join("\n");

  // Winner filter options
  const winnerOptions = variantIds.map(vid =>
    `<option value="${esc(vid)}">${esc((variantNames[vid] || vid).split(":")[0].trim())}</option>`
  ).join("");

  const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CleverType Prompt Comparison Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f0f2f5; color: #1a1a2e; padding: 24px; }
  h1 { font-size: 28px; margin-bottom: 4px; }
  .subtitle { color: #666; margin-bottom: 24px; font-size: 14px; }
  .prompt-box { background: #1a1a2e; color: #a5d6a7; padding: 16px; border-radius: 8px; font-family: monospace; font-size: 13px; white-space: pre-wrap; margin-bottom: 24px; }
  .prompt-label { color: #90caf9; font-weight: bold; margin-bottom: 4px; display: block; }

  .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); }
  .card h3 { font-size: 13px; color: #888; text-transform: uppercase; letter-spacing: .5px; margin-bottom: 8px; }
  .card .big { font-size: 24px; font-weight: 700; }
  .card .detail { font-size: 13px; color: #666; margin-top: 4px; }

  .section { background: #fff; border-radius: 12px; padding: 24px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,.1); }
  .section h2 { font-size: 18px; margin-bottom: 16px; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { background: #f8f9fa; text-align: left; padding: 10px 8px; border-bottom: 2px solid #e0e0e0; position: sticky; top: 0; cursor: pointer; white-space: nowrap; }
  th:hover { background: #e8e8e8; }
  td { padding: 8px; border-bottom: 1px solid #f0f0f0; vertical-align: top; }
  tr:hover td { background: #fafafa; }

  .input-cell { max-width: 220px; font-style: italic; color: #444; }
  .cat-badge { background: #e8eaf6; color: #3949ab; padding: 2px 8px; border-radius: 10px; font-size: 11px; white-space: nowrap; }
  .empty { color: #e53935; font-style: italic; }
  .flag-answered { background: #e53935; color: #fff; padding: 1px 6px; border-radius: 8px; font-size: 10px; font-weight: 700; letter-spacing: .3px; }
  .flag-long { background: #ff9800; color: #fff; padding: 1px 6px; border-radius: 8px; font-size: 10px; font-weight: 700; letter-spacing: .3px; }
  .flag-repeat { background: #9e9e9e; color: #fff; padding: 1px 6px; border-radius: 8px; font-size: 10px; font-weight: 700; letter-spacing: .3px; }
  .highlight-green { background: #e8f5e9; }

  .table-wrapper { overflow-x: auto; max-height: 70vh; overflow-y: auto; }
  .filter-bar { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; align-items: center; }
  .filter-bar select, .filter-bar input { padding: 6px 10px; border: 1px solid #ddd; border-radius: 6px; font-size: 13px; }
  .filter-bar label { font-size: 13px; color: #666; }

  .bar { display: inline-block; height: 18px; border-radius: 3px; }
  .bar-container { display: flex; gap: 2px; width: 200px; }
</style>
</head>
<body>

<h1>CleverType Prompt Comparison</h1>
<p class="subtitle">Cross-Model Comparison — Llama 3.1 8B vs GPT-4.1-nano — ${variantIds.length} variants — ${rows.length} samples</p>

<div class="prompt-box">
${promptsHtml}
</div>

<div class="summary-grid">
${summaryCards}
</div>

<div class="section">
  <h2>Per-Category Breakdown</h2>
  <table>
    <thead><tr><th>Category</th><th>Samples</th>${catHeaderCols}</tr></thead>
    <tbody>${catTableRows}</tbody>
  </table>
</div>

<div class="section">
  <h2>Full Comparison Table</h2>
  <div class="filter-bar">
    <label>Category:</label>
    <select id="catFilter" onchange="filterTable()"><option value="">All</option>${categories.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("")}</select>
    <label>Winner:</label>
    <select id="winFilter" onchange="filterTable()"><option value="">All</option>${winnerOptions}<option value="tie">Tie</option></select>
    <label>Flags:</label>
    <select id="flagFilter" onchange="filterTable()"><option value="">All</option><option value="answered">Answered</option><option value="long">Too Long</option><option value="repeat">Repeated</option></select>
    <label>Search:</label>
    <input id="searchBox" type="text" placeholder="filter by input text..." oninput="filterTable()">
  </div>
  <div class="table-wrapper">
    <table id="mainTable">
      <thead><tr>
        <th onclick="sortTable(this)">#</th>
        <th onclick="sortTable(this)">Category</th>
        <th>Input</th>
        ${mainHeaderCols}
        <th onclick="sortTable(this)">Winner</th>
      </tr></thead>
      <tbody>${mainTableRows}</tbody>
    </table>
  </div>
</div>

<script>
function filterTable() {
  const cat = document.getElementById("catFilter").value.toLowerCase();
  const win = document.getElementById("winFilter").value.toLowerCase();
  const flag = document.getElementById("flagFilter").value.toLowerCase();
  const search = document.getElementById("searchBox").value.toLowerCase();
  const rows = document.querySelectorAll("#mainTable tbody tr");
  rows.forEach(r => {
    const cells = r.querySelectorAll("td");
    const rowCat = cells[1]?.textContent?.toLowerCase() || "";
    const lastCell = cells[cells.length - 1]?.textContent?.trim().toLowerCase() || "";
    const rowInput = cells[2]?.textContent?.toLowerCase() || "";
    const allText = r.textContent?.toLowerCase() || "";
    let flagMatch = true;
    if (flag === "answered") flagMatch = allText.includes("answered");
    if (flag === "long") flagMatch = allText.includes("long");
    if (flag === "repeat") flagMatch = allText.includes("repeat");
    let winMatch = true;
    if (win) {
      if (win === "tie") winMatch = lastCell === "tie";
      else winMatch = lastCell.includes(win.replace("v_a_llama_b","a").replace("v_b_nano_b","b").replace("v_c_nano_custom","c"));
    }
    const show = (!cat || rowCat.includes(cat)) && winMatch && flagMatch && (!search || rowInput.includes(search));
    r.style.display = show ? "" : "none";
  });
}

function sortTable(th) {
  const table = document.getElementById("mainTable");
  const tbody = table.querySelector("tbody");
  const rows = Array.from(tbody.querySelectorAll("tr"));
  const idx = Array.from(th.parentNode.children).indexOf(th);
  const dir = th.dataset.dir === "asc" ? "desc" : "asc";
  th.dataset.dir = dir;
  rows.sort((a, b) => {
    let av = a.querySelectorAll("td")[idx]?.textContent?.trim() || "";
    let bv = b.querySelectorAll("td")[idx]?.textContent?.trim() || "";
    const an = parseFloat(av), bn = parseFloat(bv);
    if (!isNaN(an) && !isNaN(bn)) return dir === "asc" ? an - bn : bn - an;
    return dir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
  });
  rows.forEach(r => tbody.appendChild(r));
}
</script>
</body>
</html>`;

  const out = path.join(__dirname, "dashboard.html");
  fs.writeFileSync(out, html);
  console.log(`Dashboard written to ${out}`);
}

function avg(arr: number[]) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0; }
function median(arr: number[]) {
  if (!arr.length) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// ── CLI entry ───────────────────────────────────────────────────────
const args = process.argv.slice(2);

if (args.includes("--regen")) {
  const rows: Row[] = JSON.parse(fs.readFileSync(path.join(__dirname, "results.json"), "utf-8"));
  console.log(`Regenerating dashboard from ${rows.length} existing results...`);
  generateDashboard(rows);
} else if (args.includes("--rejudge")) {
  (async () => {
    const rows: Row[] = JSON.parse(fs.readFileSync(path.join(__dirname, "results.json"), "utf-8"));
    const variantIds = Object.keys(rows[0]?.variants || {});
    const activeVariants = VARIANTS.filter(v => variantIds.includes(v.id));
    console.log(`Re-judging ${rows.length} existing results...\n`);
    await judgeRows(rows, activeVariants);
    fs.writeFileSync(path.join(__dirname, "results.json"), JSON.stringify(rows, null, 2));
    console.log(`\nSaved results.json`);
    generateDashboard(rows);
  })().catch(e => { console.error("Fatal:", e); process.exit(1); });
} else {
  const variantIdx = args.indexOf("--variant");
  const variantFilter = variantIdx !== -1 ? args[variantIdx + 1] : undefined;
  main(variantFilter).catch(e => { console.error("Fatal:", e); process.exit(1); });
}
