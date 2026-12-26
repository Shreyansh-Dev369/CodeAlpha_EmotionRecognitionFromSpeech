# SpeechSense Design System

This document defines the visual language for the Phase 7 Streamlit application and any exported evaluation figures. No full UI is built in Phase 1; these tokens exist so implementation stays coherent when UI work starts.

## Brand identity

- **Name**: SpeechSense
- **Descriptor**: Speech Emotion Recognition and Audio Intelligence
- **Aesthetic direction**: Editorial audio laboratory — precision signal instrumentation paired with archival notebook typography.
- **Voice**: Technical, measured, transparent. Frame outputs as acoustic pattern classification with model confidence, never mind-reading or clinical judgment.

## Design principles

1. **Signal over ornament**: Waveforms, spectrograms, class probability bars, and model metadata carry the screen. Avoid decorative blurs, glowing borders, or filler metric cards.
2. **Dark laboratory canvas with print counterpart**: Audio amplitude traces and mel spectrograms read cleanly against low-luminance slate/ink grounds without glare. Static reports and exported light figures use a paired warm-paper token set.
3. **One restrained primary accent**: Use oscilloscope lime (`#C6E05E`) solely for active focus, selected controls, playback position, and primary call-to-action emphasis.
4. **Never rely on color alone**: Every predicted emotion label, confidence indicator, and validation state pairs color with explicit text, numeric values, or iconography.
5. **High-density legibility**: Tabular numerals for timestamps, frequencies, durations, and probabilities; sharp hairline rules instead of nested heavy boxes.

## Color tokens

### Primary theme (Laboratory Dark)

| Token | Hex | Role | Contrast check (WCAG 2.2) |
| --- | --- | --- | --- |
| `--color-bg` | `#0F1214` | Primary page canvas | Base |
| `--color-surface` | `#161A1D` | Panels, plot frames, control rails | Elevated step from base |
| `--color-surface-raised` | `#1E2327` | Active row, hovered control, input fill | Interactive step |
| `--color-border` | `#2A3136` | Hairline grid rules and dividers | Non-text divider |
| `--color-text-primary` | `#ECE7DC` | Headings, body copy, primary values | 15.25:1 on bg / 14.20:1 on surface |
| `--color-text-secondary` | `#B5B0A4` | Labels, captions, table headers | 8.69:1 on bg / 8.10:1 on surface |
| `--color-text-muted` | `#8F8A7F` | Axis ticks, tertiary timestamps | 5.47:1 on bg / 5.09:1 on surface |
| `--color-accent` | `#C6E05E` | Active state, focus ring, playhead, primary button fill | 12.74:1 on bg / 11.86:1 on surface |
| `--color-on-accent` | `#0F1214` | Text placed on `--color-accent` buttons | 12.74:1 on accent |
| `--color-warning` | `#D9A441` | Low-confidence caution, non-fatal warnings | 7.78:1 on surface |
| `--color-error` | `#DF7A6B` | Invalid audio, validation errors | 5.95:1 on surface |

### Companion theme (Report / Print Light)

Use for exported matplotlib figures or light documentation embeds when a dark frame would print poorly.

| Token | Hex | Role | Contrast check (WCAG 2.2) |
| --- | --- | --- | --- |
| `--light-bg` | `#F6F3EC` | Warm archival paper ground | Base |
| `--light-ink` | `#16191B` | Primary text and plot axes | 15.94:1 on light bg |
| `--light-secondary` | `#4C5256` | Secondary metadata and grid labels | 7.15:1 on light bg |
| `--light-accent` | `#4E6110` | Darkened olive-lime highlight for text/rules | 6.23:1 on light bg |

### Emotion category palette (muted, text-paired)

Reserved for probability bars, confusion matrix highlights, and scatter plots. Always show the category name and numeric score alongside color.

| Emotion | Hex | Contrast on `#161A1D` | Contrast on `#0F1214` |
| --- | --- | --- | --- |
| Neutral | `#A8A59E` | 7.12:1 | 7.65:1 |
| Calm | `#7FB5A8` | 7.57:1 | 8.13:1 |
| Happy | `#D8BE6B` | 9.58:1 | 10.29:1 |
| Sad | `#7A9EC4` | 6.26:1 | 6.73:1 |
| Angry | `#D97B6C` | 5.84:1 | 6.27:1 |
| Fearful | `#B091C8` | 6.44:1 | 6.92:1 |
| Disgust | `#8FAD6A` | 6.96:1 | 7.48:1 |
| Surprised | `#DF9A68` | 7.47:1 | 8.02:1 |

For mel spectrograms and continuous heatmaps, prefer perceptually uniform colormaps (`cividis`, `inferno`, or `magma`) rather than `jet` or rainbow gradients.

## Typography

- **UI and display**: `IBM Plex Sans`, fallback `-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`.
- **Technical data, axes, and telemetry**: `IBM Plex Mono`, fallback `"Cascadia Mono", ui-monospace, SFMono-Regular, monospace`, with `font-variant-numeric: tabular-nums`.

| Role | Font | Size | Weight | Line height |
| --- | --- | --- | --- | --- |
| Page title | IBM Plex Sans | `28px`–`32px` | `600` | `1.15` |
| Section heading | IBM Plex Sans | `18px`–`20px` | `600` | `1.25` |
| Body copy | IBM Plex Sans | `15px` | `400` | `1.55` |
| Control / UI label | IBM Plex Sans | `13px` | `500` | `1.35` |
| Predicted class readout | IBM Plex Sans | `24px` | `600` | `1.2` |
| Numeric telemetry / confidence | IBM Plex Mono | `13px`–`14px` | `500` | `1.35` |
| Axis ticks / captions | IBM Plex Mono | `11px`–`12px` | `400` | `1.3` |

Avoid mixing more than two font families. Keep prose line lengths under `70ch`.

## Spacing and layout grid

Base unit: `4px`.

- Tokens: `--space-1: 4px`, `--space-2: 8px`, `--space-3: 12px`, `--space-4: 16px`, `--space-6: 24px`, `--space-8: 32px`, `--space-12: 48px`, `--space-16: 64px`.
- Maximum content width: `1200px` centered, `24px` desktop horizontal gutter (`16px` mobile).
- Desktop structure: asymmetric two-column workspace — slim input/model control rail (`280px`–`320px`) alongside a main acoustic inspection stage (waveform above mel spectrogram / MFCC view, ranked confidence distribution below).
- Collapse cleanly to a single stacked column below `900px` with audio input first, prediction summary second, and visual diagnostics third.

## Borders, radius, and surface elevation

- Prefer flat tonal shifts (`--color-bg` → `--color-surface` → `--color-surface-raised`) and `1px solid var(--color-border)` hairlines over drop shadows.
- Corner radius: `0px`–`2px` for plot frames, data tables, and section bands; `4px` for buttons, inputs, and select controls; `9999px` only for playback/status indicator dots.
- No box shadows, glow rings, or translucent glass blur.

## Iconography and graphical details

- Use a single minimal linear icon set (e.g., Lucide/Material outline at `1.5px` stroke, `16px`–`20px`) only for functional controls (upload, record, play, pause, reset, download, warning).
- Keep hairline oscilloscope tick rules and minimal axis markings for plots rather than decorative illustrations.
- No emoji in UI chrome, headings, or navigation.

## Accessibility requirements

- Meet WCAG 2.2 Level AA (`>= 4.5:1` for normal text, `>= 3:1` for large text and non-text UI boundaries/focus indicators).
- Keyboard-reachable controls with visible `2px solid var(--color-accent)` focus outline and `2px` offset.
- Explicit text alternatives (`aria-label` or visible caption/data table) for waveforms, spectrograms, and confidence charts.
- Do not rely on audio playback alone or color alone to convey results.
- Keep interactive hit targets at least `40px` high on desktop and `44px` on touch viewports.

## Motion principles

- Functional state transitions only (`120ms`–`220ms`, `cubic-bezier(0.2, 0, 0, 1)`): hover borders, drawer/expander disclosure, and active bar width updates when inference finishes.
- No idle pulsing, floating elements, parallax banners, or looping background animations.
- Honor `prefers-reduced-motion: reduce` by disabling non-essential transitions.

## Explicit anti-patterns

Do not introduce any of the following in Phase 7:

- Purple/blue gradient hero backgrounds or neon glows.
- Translucent glassmorphic card stacks.
- Oversized rounded cards (`>=16px` radius) repeating KPI tiles with dummy metrics.
- Placeholder charts or fake accuracy figures before a trained model produces them.
- Unrequested marketing taglines or AI buzzword banners.
