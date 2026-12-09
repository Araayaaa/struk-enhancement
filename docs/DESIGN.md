# DESIGN.md — Specwright Design Rules

This document captures the UI, interaction, and system design rules used in Specwright, derived from `app/globals.css`, `app/page.tsx`, `components/*.tsx`, `docs/PRD.md`, and `docs/AGENTS.md`.

---

## 1. Visual & UI Design Rules

### Geometry & Surfaces
- **Sharp corners everywhere (`0px` radius):** Never use `rounded-*` utility classes (`rounded`, `rounded-md`, `rounded-lg`, etc.) on sections, inputs, buttons, lists, or status banners.
- **Hairline borders over shadows:** Separate containers and list items with 1px borders (`border border-neutral-800`, `divide-y divide-neutral-800`) rather than drop shadows or elevation.

### Typography
- **Monospace throughout:** Everything uses the system monospace stack defined in `app/globals.css`:
  ```css
  --font-mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Monaco, "Cascadia Mono",
    "Segoe UI Mono", "Roboto Mono", monospace;
  ```
- **Form control inheritance:** `input`, `textarea`, `select`, and `button` must inherit `font-family: inherit` so browser defaults never break the mono face.
- **Hierarchy:**
  - Page titles: `text-2xl` or `text-3xl font-semibold tracking-tight`
  - Section labels: `text-xs` or `text-sm font-medium uppercase tracking-wider text-neutral-500`
  - Body, inputs, and primary buttons: `text-sm`
  - Metadata, badges, helper copy, and secondary links: `text-xs`

### Color Palette (Dark Neutral + Semantic Accents)
- **Color scheme:** `color-scheme: dark` on `:root`; page canvas is `bg-neutral-950 text-neutral-200 antialiased`.
- **Inputs & recessed panels:** `bg-neutral-900 border border-neutral-800`, focusing with `focus:border-neutral-500 focus:outline-none`.
- **Buttons & actions:**
  - Primary CTA: high-contrast inverted block (`bg-neutral-100 px-4 py-2 text-sm font-medium text-neutral-900 disabled:opacity-40`).
  - Secondary CTA: outlined (`border border-neutral-700 px-4 py-2 text-sm text-neutral-300 disabled:opacity-40`).
  - Tertiary actions: muted underlined text (`text-xs text-neutral-500 underline`).
- **Semantic colors (sparingly, never color-only):**
  - **Emerald** (`text-emerald-400`, `border-emerald-700 bg-emerald-950/40`): approved/kept core features, completed PRD banner.
  - **Amber** (`text-amber-400`, `text-amber-500`): required agenda indicator (`●`), deferred v2 features, empty required slot warnings.
  - **Red** (`text-red-400`): cut features, validation/request errors.

### Layout & Density
- **Desktop-first single column:** Centered `mx-auto max-w-3xl px-6` container (`py-16` on home, `py-12` in the wizard). Do not design mobile-first layouts (`docs/PRD.md` NG5).
- **Compact, scannable density:** Keep controls inline and metadata compact (e.g., `archetype · mode`, inline phase tabs, 3-column cut-list grid).

### Interaction & Accessibility (NFR-10)
- **Keyboard-first gates:** `⌘↵` / `Ctrl+↵` submits the current phase gate (`Approve & continue`).
- **Symbols paired with color:** Never rely on color alone—pair status colors with glyphs (`●` required agenda, `•` required, `✓` approved/confirmed, `⏭` skipped, `✎` corrected, `†` assumed, `⚑` unverified, `📖` doc verified, `⚠️` unknown).
- **No secret inputs in UI:** API keys and tokens live in `.env` only; never add UI inputs or reveal toggles for secrets.

---

## 2. System & Document Design Rules

1. **The LLM never writes the document:** LLM calls live solely in `lib/llm.ts`, return Zod-validated JSON (`lib/contracts.ts`), get one automatic repair retry, and always have a deterministic fallback. Pure renderers (`lib/render/prd.ts`, `lib/agentsmd.ts`, `lib/export.ts`) own headings, tables, order, and markdown assembly.
2. **Fact provenance is code-enforced:** Every slot carries `source` and `confidence`. User-owned values (`user_stated`, `user_confirmed`, `user_corrected`) cannot be overwritten by `model_*` deltas. `model_assumed` renders with `†`; `unverified` or `< 0.5` confidence renders with `⚑`.
3. **Missing over invented:** Empty required slots render as explicit `⚠️ UNKNOWN — needs decision` blocks rather than fabricated prose.
4. **Hard scope & stack enforcement:** Features without a citable user need are cut (`lib/scope.ts`, FR-14), core features are capped by the simplicity budget (FR-13), and user stack preferences/refusals are enforced as hard errors (`lib/stack.ts`, FR-22).
5. **Local-only safety:** Bind loopback only (`127.0.0.1`, `::1`, `localhost`), validate slugs and path prefixes before writing outside the repo (`lib/vault.ts`), and back up overwritten files into `.trash/`.
