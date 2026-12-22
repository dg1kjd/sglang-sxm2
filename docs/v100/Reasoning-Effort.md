# Reasoning effort

GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Muse Glimmer 1.5 30B, DeepSeek-V4.1-Flash
and Hy4-flash were trained to read a reasoning-effort hint in the prompt. The
templates of SenseNova-Loop-9B and Sophon-Realtime-v2-29B have no effort levels, only
thinking on or off ([SenseNova](SenseNova-Loop-9B.md), [Sophon](Sophon-Realtime-v2-29B.md)). The server writes that hint into the prompt and does nothing else. It
never cuts the thinking short. `max_tokens` is the only hard limit, and
Anthropic `thinking.budget_tokens` is accepted but not enforced.

Set the effort with `reasoning_effort` (OpenAI `/v1/chat/completions`) or
`output_config.effort` (Anthropic `/v1/messages`, which is what Claude Code's
effort setting sends).

| Requested | GLM-5.3-Flash | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | Hy4-flash | Qwen4-35B-A3B | Muse Glimmer 1.5 |
|---|---|---|---|---|---|---|
| nothing | Max | xhigh | 75 (high) | high | high | xhigh (512) |
| `low` | Low | low | 50 | high | low | low (8) |
| `medium` | High | medium (no hint) | 75 | high | high | medium (32) |
| `high` | High | xhigh | 75 | high | high | high (256) |
| `xhigh` | Max | xhigh | 75 | max | xhigh | xhigh (512) |
| `max` | Max | xhigh | 100 | max | xhigh | xhigh (512) |
| float in [0, 0.99] | Max | rejected (HTTP 400) | value × 100 | rejected (HTTP 400) | 0: off, below 1/3: low, below 2/3: high, else xhigh | rejected (HTTP 400) |
| `minimal` | Low | low | 75 | high | low | low (8) |
| `none` | Max | thinking off | thinking off | thinking off | thinking off | low (8) |

What reaches the model:

- **GLM-5.3-Flash:** `Reasoning Effort: Low`, `High` or `Max`. Anything the
  template does not know renders as Max. The model always thinks; Anthropic
  `thinking: {"type": "disabled"}` is rejected.
- **Qwen3.8-Flash-Next:** a sentence in the system prompt. `low` asks for brief
  thinking, `xhigh` for careful thinking, `medium` adds no sentence. Turn thinking
  off with `reasoning_effort: "none"`, `"chat_template_kwargs": {"enable_thinking": false}`
  or Anthropic `thinking: {"type": "disabled"}`.
- **Qwen4-35B-A3B:** the template's own effort levels `low`, `high` and `xhigh`
  (`medium` maps to `high`). Thinking is on at `high` when nothing is set. Turn it
  off with `reasoning_effort: "none"`, `"chat_template_kwargs": {"enable_thinking": false}`
  or Anthropic `thinking: {"type": "disabled"}`.
- **Muse Glimmer 1.5 30B:** `Reasoning strength: N.` in the system prompt, with N as in the
  table. The model always thinks; Anthropic `thinking: {"type": "disabled"}` is
  rejected. A system prompt that already contains `Reasoning strength:` replaces the
  template's own line, so an exact number can be set there.
- **DeepSeek-V4.1-Flash:** `Reasoning Effort: N (range 1-100, ...)` at the start
  of the conversation, only in thinking mode. OpenAI requests think only when
  they carry a `reasoning_effort` or `"chat_template_kwargs": {"thinking": true}`;
  Anthropic requests think when `thinking` is enabled or adaptive. An exact level
  goes in `"chat_template_kwargs": {"thinking": true, "reasoning_effort": 40}`.
  Unknown strings fall back to 75 with a warning in the server log.
  `SGLANG_DSV41_REASONING_EFFORT` changes the default.
- **Hy4-flash:** `reasoning_effort:high`, `max` or `no_think` in the prompt; the
  template knows no other level. Thinking is on unless the request asks for
  `none`, `"chat_template_kwargs": {"reasoning_effort": "no_think"}` or
  Anthropic `thinking: {"type": "disabled"}`. Claude Code's default `xhigh`
  runs at `max`.
