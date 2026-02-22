import { NextRequest, NextResponse } from 'next/server';
import Groq from 'groq-sdk';

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

const SYSTEM_PROMPT = `You are a phone keyboard's predictive text engine. Predict the next 3-5 words this same person will type.
Never answer questions — predict the same person's next thought after the question mark.
Never switch speakers. Always continue as the same writer. Never use agreement phrases like "I know right" or "same" — those imply a second speaker.
Keep completions self-contained — avoid trailing conjunctions or dangling words.
For short inputs (1-3 words), predict just 2-3 more words.
Raw predicted words only.`;

const FEW_SHOT: Array<{ role: "user" | "assistant"; content: string }> = [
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

export async function POST(req: NextRequest) {
  try {
    const { text } = await req.json();

    const startTime = Date.now();

    const completion = await groq.chat.completions.create({
      messages: [
        {
          role: "system",
          content: SYSTEM_PROMPT
        },
        ...FEW_SHOT,
        {
          role: "user",
          content: `[TEXT]\n${text.trim()}\n[PREDICT NEXT WORDS]`
        }
      ],
      model: "llama-3.1-8b-instant",
      temperature: 0.2,
      top_p: 0.9,
      max_tokens: 12,
      stop: ["\n"],
      stream: false,
    });

    const endTime = Date.now();
    const latency = endTime - startTime;

    const usage = completion.usage;
    return NextResponse.json({
      suggestion: completion.choices[0]?.message?.content || '',
      metrics: {
        input_tokens: usage?.prompt_tokens || 0,
        output_tokens: usage?.completion_tokens || 0,
        total_tokens: usage?.total_tokens || 0,
        latency: latency,
        completion_time: latency / 1000,
        model: "llama-3.1-8b-instant",
        timestamp: new Date().toISOString(),
      }
    });
  } catch (error: any) {
    console.error('API Error:', error);
    return NextResponse.json(
      { error: error.message || 'Failed to generate completion' },
      { status: 500 }
    );
  }
}
