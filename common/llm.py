"""Model backends. Each returns a function: messages -> reply text."""
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


def read_reply(res):
    """Return (answer text, token usage) from a streamed or plain response. Reasoning is discarded."""
    if "text/event-stream" not in res.headers.get("Content-Type", ""):
        data = json.load(res)
        return data["choices"][0]["message"].get("content") or "", data.get("usage") or {}
    parts, usage, finished = [], {}, False
    for raw in res:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            finished = True
            break
        chunk = json.loads(payload)
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            parts.append((choice.get("delta") or {}).get("content") or "")
            finished = finished or bool(choice.get("finish_reason"))
    if not finished:
        raise ValueError("stream ended early")
    return "".join(parts), usage


class Chat:
    """Any OpenAI-compatible endpoint (GLM, Ollama). Keeps a token count."""

    def __init__(self, base_url, model, api_key="", **extra):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key, self.extra = model, api_key, extra
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0}

    def __call__(self, messages, **extra):
        # Streaming keeps gateways from timing out (HTTP 524) while the model is still thinking.
        body = json.dumps({"model": self.model, "messages": messages, "stream": True,
                           "stream_options": {"include_usage": True}, **self.extra, **extra}).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "sql-finetune-study"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=600) as res:
                    text, usage = read_reply(res)
                break
            except urllib.error.HTTPError as e:
                if e.code not in (408, 429, 500, 502, 503, 520, 522, 524, 529) or attempt == 4:
                    raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from e
                print(f"  HTTP {e.code}, retrying", flush=True)
            except (OSError, http.client.HTTPException, ValueError) as e:  # dropped or cut-off reply
                if attempt == 4:
                    raise RuntimeError(f"request failed: {e}") from e
                print(f"  request failed ({str(e)[:80]}), retrying", flush=True)
            time.sleep(2 ** attempt * 3)
        for k in self.tokens:
            self.tokens[k] += usage.get(k) or 0
        return text


def glm():
    load_env()
    missing = [k for k in ("GLM_BASE_URL", "GLM_API_KEY") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env (copy .env.example).")
    # "max" scored 95.5% on dev against 84.5% without it. Set it empty for an API that rejects the field.
    effort = os.getenv("GLM_REASONING_EFFORT", "max")
    extra = {"reasoning_effort": effort} if effort else {}
    return Chat(os.environ["GLM_BASE_URL"], os.getenv("GLM_MODEL", "glm-5.3-flash"), os.environ["GLM_API_KEY"], **extra)


def litert(path, max_tokens=512):
    import litert_lm

    engine = litert_lm.Engine(str(path), backend=litert_lm.Backend.GPU())

    def ask(messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        with engine.create_conversation(messages=[litert_lm.Message.system(system)],
                                        thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
                                        max_output_tokens=max_tokens) as conv:
            reply = conv.send_message(user)
        return "".join(c.get("text", "") for c in reply["content"])

    return ask


def hf(path, max_tokens=512, max_seq_length=4096):
    """Unconverted model or LoRA folder, on the training PC."""
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastModel.from_pretrained(model_name=str(path), max_seq_length=max_seq_length, load_in_4bit=False)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")
    FastModel.for_inference(model)

    def ask(messages):
        parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        inputs = tokenizer.apply_chat_template(parts, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", enable_thinking=False).to("cuda")
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return ask
