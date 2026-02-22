import * as fs from 'fs';

const data = JSON.parse(fs.readFileSync('benchmark/results.json', 'utf-8'));
const variants = ['v_a_role_inline', 'v_b_role_fewshot', 'v_c_role_prefill'];

const wins: Record<string, number> = { v_a_role_inline: 0, v_b_role_fewshot: 0, v_c_role_prefill: 0, tie: 0 };
const totalScores: Record<string, number> = { v_a_role_inline: 0, v_b_role_fewshot: 0, v_c_role_prefill: 0 };
const answered: Record<string, number> = { v_a_role_inline: 0, v_b_role_fewshot: 0, v_c_role_prefill: 0 };

data.forEach((row: any) => {
  let best: string | null = null, bestScore = -1;
  let tied = false;
  variants.forEach(v => {
    const r = row.variants[v];
    if (!r || !r.scores) return;
    const j = r.scores;
    const score = (j.relevance + j.tone_match + j.naturalness + j.length_appropriate) / 4;
    totalScores[v] += score;
    if (j.answered) answered[v]++;
    if (score > bestScore) { bestScore = score; best = v; tied = false; }
    else if (score === bestScore) { tied = true; }
  });
  if (tied) wins.tie++;
  else if (best) wins[best]++;
});

console.log('=== GPT-4.1 Judge Results ===\n');
console.log('Wins:');
for (const [k, v] of Object.entries(wins)) {
  console.log(`  ${k}: ${v}`);
}
console.log('\nAvg scores (out of 5):');
for (const v of variants) {
  console.log(`  ${v}: ${(totalScores[v] / data.length).toFixed(2)}`);
}
console.log('\nAnswered (speaker switch — bad):');
for (const v of variants) {
  console.log(`  ${v}: ${answered[v]}`);
}

// Per-category breakdown for non-ties
console.log('\n=== Non-tie breakdown by category ===');
const catWins: Record<string, Record<string, number>> = {};
data.forEach((row: any) => {
  let best: string | null = null, bestScore = -1;
  let tied = false;
  variants.forEach(v => {
    const r = row.variants[v];
    if (!r || !r.scores) return;
    const j = r.scores;
    const score = (j.relevance + j.tone_match + j.naturalness + j.length_appropriate) / 4;
    if (score > bestScore) { bestScore = score; best = v; tied = false; }
    else if (score === bestScore) { tied = true; }
  });
  if (!tied && best) {
    if (!catWins[row.category]) catWins[row.category] = {};
    catWins[row.category][best] = (catWins[row.category][best] || 0) + 1;
  }
});

for (const [cat, w] of Object.entries(catWins).sort()) {
  console.log(`  ${cat}: ${JSON.stringify(w)}`);
}

// Show detailed breakdown of cases where A or C won (B lost)
console.log('\n=== Cases where B LOST (A or C won) ===\n');
data.forEach((row: any) => {
  let best: string | null = null, bestScore = -1;
  let tied = false;
  const scores: Record<string, number> = {};
  variants.forEach(v => {
    const r = row.variants[v];
    if (!r || !r.scores) return;
    const j = r.scores;
    const score = (j.relevance + j.tone_match + j.naturalness + j.length_appropriate) / 4;
    scores[v] = score;
    if (score > bestScore) { bestScore = score; best = v; tied = false; }
    else if (score === bestScore) { tied = true; }
  });
  if (!tied && best && best !== 'v_b_role_fewshot') {
    console.log(`[${row.category}] Input: "${row.input}"`);
    console.log(`  Winner: ${best}`);
    for (const v of variants) {
      const r = row.variants[v];
      if (!r) continue;
      const s = r.scores;
      const marker = v === best ? ' <<<' : '';
      console.log(`  ${v}:`);
      console.log(`    suggestion: "${r.suggestion}"`);
      console.log(`    scores: rel=${s.relevance} tone=${s.tone_match} nat=${s.naturalness} len=${s.length_appropriate} avg=${scores[v].toFixed(2)} answered=${s.answered}${marker}`);
    }
    console.log('');
  }
});
