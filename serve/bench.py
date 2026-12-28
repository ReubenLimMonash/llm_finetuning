"""Time the model on the Pi with prompts of about 1k, 2k and 4k tokens.

  python3 serve/bench.py model.litertlm

Needs only litert-lm-api. Token counts are approximate (4 characters per token).
A 4k prompt needs a model converted with a cache length above 4096, such as the packaged one.
"""
import sys
import time

import litert_lm

FILLER = "machine_log(mach_id, shift_cd, start_ts, end_ts, qty_good, qty_scrap, note_text)\n"


def main():
    engine = litert_lm.Engine(sys.argv[1], backend=litert_lm.Backend.CPU())
    for tokens in (1000, 2000, 4000):
        system = "Reply with one SQL statement only.\n" + FILLER * (tokens * 4 // len(FILLER))
        try:
            with engine.create_conversation(messages=[litert_lm.Message.system(system)],
                                            thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
                                            max_output_tokens=100) as conv:
                started, first, text = time.time(), None, ""
                for chunk in conv.send_message_async("Total scrap per shift for each machine last month?"):
                    first = first or time.time() - started
                    text += "".join(c.get("text", "") for c in chunk.get("content", []))
                total = time.time() - started
            print(f"~{tokens} tokens: first output after {first:.1f} s, finished in {total:.1f} s, {len(text)} characters")
        except Exception as e:
            print(f"~{tokens} tokens: failed ({e})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main()
