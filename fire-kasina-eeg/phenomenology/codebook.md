# Codebook: spoken post-session reports (descriptive, post hoc)

**Source:** transcripts (not public) of spoken reports given after the kasina rounds. The prompt asked how the nimitta looked (colour, shape, flickering, aura) and how it changed over time, then whether there was anything else about the experience.

**Unit:** one participant. All rounds are pooled. A code is 1 if the feature is mentioned at least once, and 0 otherwise. A 0 does not mean the feature was absent.

**Evidence:** every coded instance is backed by a verbatim excerpt in the authors' private coding file, and a script checks that each excerpt occurs in the transcript. The public file `phenomenology_codes.csv` lists the coded instances (participant, code) without the excerpts, because the transcripts are not shared.

**Status:** first pass by a large language model (Claude, Anthropic; 17 Nov 2026). Second pass by Claude Opus 5.5 (5 Dec 2026), which re-read all transcripts, reviewed every code and proposed 10 changes. The first author then reviewed all 200 second-pass decisions against the verbatim excerpts and their context and changed 3. `phenomenology_codes.csv` is the final coding after that review. No second human coder was involved.

## Colours (of the nimitta or its immediate surround)

Code each colour named by the participant. A colour counts whether it was seen at onset, in the core, in the border or in a later phase.

| Code | Include |
| --- | --- |
| col_red | red, deep red, "close to red" |
| col_orange | orange, dark orange |
| col_yellow | yellow, golden |
| col_green | green, including faint green |
| col_blue | blue, bluish, sapphire |
| col_purple | purple, dark purple |
| col_white | white, translucent white |
| col_black | black or dark as a colour of the nimitta, its border or a later phase |
| col_flame | "the colour of the flame", if no hue is named |

`any_hue` (derived) is 1 if any of red, orange, yellow, green, blue, purple or white is named.

`colour_prompted` marks reports where the researcher asked about colour directly. It is not counted as a feature.

## Features

| Group | Code | Definition |
| --- | --- | --- |
| Colour | colour_change | The colour of the nimitta or its surround changed within a round, including a change to black. Dimming alone does not count. |
| Colour | dark_or_inverted | The nimitta became dark or black, or was described as a negative or inverted image of the flame. |
| Form | shape_flame_oval_drop | Flame-like, oval, egg-shaped or drop-shaped. |
| Form | shape_round_dot | Round, a dot or a circle. |
| Form | shape_other | Any other named shape (rectangle, diamond, heart). |
| Form | shape_change | The shape changed during a round. |
| Form | surround | Aura, glow, halo, rings, fuzzy edge, border or outline around the nimitta. |
| Motion | drift | The nimitta moved or drifted across the visual field. |
| Motion | flicker | Flickering, flashing, pulsing or wobbling edges. |
| Motion | rotation | The nimitta or its surround rotated, spiralled or swirled. |
| Time course | brighten | The nimitta became brighter at onset or when attended to. |
| Time course | shrink | The nimitta became smaller over time. |
| Time course | grow | The nimitta became larger or seemed to come closer. |
| Time course | intermittent | The nimitta disappeared and came back within a round. |
| Time course | gradual_fade | The nimitta dimmed or shrank gradually until it merged with the dark. |
| Other | attention_effect | The participant related a change in the nimitta to attention, focus or effort. |
| Other | other_imagery | Other visual content: background imprint, lines, shadows, small lights, floaters, multiple copies, hypnagogic scenes. |

## Recorded but not counted

- **no_nimitta:** sub18 reported no after-image at all.
- **affect_positive / affect_negative:** emotional tone.
- **body:** bodily sensations.
- **other_experience:** non-visual content, such as a song in the mind.
- **no_colour_change / no_flicker:** explicit denials.
