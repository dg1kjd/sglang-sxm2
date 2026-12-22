"""Warm the Sophon thinker after it reports ready: the request shapes Sophon's gateway sends (turn question and think-level
question with logprobs, a thought with thinking on, a speaker clause continued from a prefilled assistant turn on the base
weights and on the identity LoRA if one is loaded), alone, then together, then arriving while a streamed thought is
decoding (the order of a real turn), then bursts of 5..8 turn questions, each over a short synthetic audio clip, then long
prompts (a conversation of ~900 tokens) alone and 2 and 3 at a time. The first real turns otherwise pay the
Triton/TileLang JIT compiles of the audio, LoRA and speculative paths (5-45 s stalls).
Usage: python warmup_thinker.py URL MODEL [SPEAKER_MODEL]"""
import base64, concurrent.futures, io, json, math, sys, time, urllib.request, wave

URL, MODEL = sys.argv[1].rstrip("/"), sys.argv[2]
SPEAKER = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else MODEL


def clip_b64(seconds=2.0, sr=16000):
    """A gliding tone with a little noise: enough for the audio encoder and the projector to run."""
    n = int(seconds * sr); buf = io.BytesIO(); seed = 12345; frames = bytearray()
    for i in range(n):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        x = 0.3 * math.sin(2 * math.pi * (220 + 80 * i / n) * i / sr) + 0.02 * (seed / 0x7FFFFFFF - 0.5)
        frames += int(max(-1.0, min(1.0, x)) * 32767).to_bytes(2, "little", signed=True)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode()


AUDIO = {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + clip_b64()}}
REQUESTS = {
    "turn question": dict(model=MODEL, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20,
                          chat_template_kwargs={"enable_thinking": False},
                          messages=[{"role": "user", "content": [AUDIO, {"type": "text", "text": "Is the speaker done? Answer A or B."}]}]),
    "think level": dict(model=MODEL, temperature=0, max_tokens=1, logprobs=True, top_logprobs=5,
                        chat_template_kwargs={"enable_thinking": False},
                        messages=[{"role": "user", "content": [AUDIO, {"type": "text", "text": "Does this need thinking? A. No B. Yes"}]}]),
    "thought": dict(model=MODEL, temperature=0, max_tokens=64, chat_template_kwargs={"enable_thinking": True},
                    messages=[{"role": "user", "content": [AUDIO]}]),
    "speaker": dict(model=SPEAKER, temperature=0, max_tokens=24, add_generation_prompt=False,
                    chat_template_kwargs={"enable_thinking": False, "prefill_last": True},
                    messages=[{"role": "user", "content": [AUDIO]}, {"role": "assistant", "reasoning": "A short friendly reply.", "content": ""}]),
}
if SPEAKER != MODEL:   # with a LoRA speaker, the base weights too
    REQUESTS["speaker (base)"] = dict(REQUESTS["speaker"], model=MODEL)


def long_question(number):
    """A turn question after ~900 tokens of text; the number in front keeps the prefix cache from shortening it."""
    text = "Conversation %d.\n" % number + "".join("Line %d: value %d, state ok.\n" % (n, n * 7 % 113) for n in range(64))
    ask = REQUESTS["turn question"]
    return dict(ask, messages=[{"role": "system", "content": text}] + ask["messages"])


def post(name):
    t0 = time.monotonic(); body = REQUESTS[name] if isinstance(name, str) else long_question(name)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        json.loads(r.read())
    return name, time.monotonic() - t0


def streamed_thought():
    """The thought as the gateway sends it: streamed, long enough to still be decoding when the other requests arrive."""
    body = dict(REQUESTS["thought"], max_tokens=160, stream=True)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for _ in r:
            pass


def main():
    t0 = time.monotonic(); times = []
    for name in REQUESTS:
        times.append("%s %.1f s" % post(name))
    with concurrent.futures.ThreadPoolExecutor(len(REQUESTS)) as ex:
        list(ex.map(post, REQUESTS))
    # A real turn: the thought starts first; the turn and think-level questions and the speaker arrive while it decodes.
    others = [n for n in REQUESTS if n != "thought"]
    for k in range(1, len(others) + 1):
        with concurrent.futures.ThreadPoolExecutor(k + 1) as ex:
            th = ex.submit(streamed_thought); time.sleep(0.3)
            list(ex.map(post, others[:k])); th.result()
    # Larger batches: bursts of 5..8 turn questions arriving together.
    for k in range(5, 9):
        with concurrent.futures.ThreadPoolExecutor(k) as ex:
            list(ex.map(post, ["turn question"] * k))
    # Prompts of several hundred tokens use other prefill kernels, one build for a single request and one for several.
    for numbers in ([1], [2, 3], [4, 5, 6]):
        with concurrent.futures.ThreadPoolExecutor(len(numbers)) as ex:
            list(ex.map(post, numbers))
    print("Sophon thinker: warm-up done in %.0f s (%s)" % (time.monotonic() - t0, ", ".join(times)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:   # a failed warm-up only costs the first turn its compile time
        print("Sophon thinker: warm-up failed: %s" % str(e)[:300], flush=True)
