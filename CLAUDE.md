# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NextSentenceWeb is a next-word prediction web app. Users type in a textarea and get inline autocomplete suggestions (2-4 words) that can be accepted with Tab. It tracks and displays per-call API metrics (token counts, latency) and session-level statistics.

## Commands

- `npm run dev` — Start dev server
- `npm run build` — Production build
- `npm run lint` — ESLint
- `npm start` — Start production server

## Architecture

Single-page Next.js 14 app (App Router) with Tailwind CSS. There are only two source files that matter:

- **`app/page.tsx`** — Client component with all UI and state. Triggers a completion request when the user presses space. Suggestions appear as ghost text; Tab accepts them. Metrics accumulate in local state and render below the editor.
- **`app/api/complete/route.ts`** — POST endpoint that dispatches to Groq (Llama 3.1 8B) or OpenAI (GPT-4.1 Nano, GPT-5 Nano) based on a `model` field in the request body. Returns the suggestion text plus usage/latency metrics.

## Key Details

- The `@/*` path alias maps to the project root (tsconfig paths).
- API keys (`GROQ_API_KEY`, `OPENAI_API_KEY`) are read from `.env.local`.
- The model list in `page.tsx` (`MODELS` array) and the branching logic in `route.ts` must stay in sync when adding/removing models.
- Each model branch in `route.ts` uses a different system prompt and parameters — Groq uses a terse inline prompt while OpenAI models use a shared `SYSTEM_PROMPT` function.
