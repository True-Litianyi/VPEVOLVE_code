import json
import os
import urllib.request


def _token_count(model, body):
    endpoint = model["tokenize_endpoint"]
    headers = {"Content-Type": "application/json"}
    if model.get("api_key_env"):
        headers["Authorization"] = "Bearer " + os.environ[model["api_key_env"]]
    request = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=60) as response:
        count = json.load(response)["count"]
    if type(count) is not int or count < 0:
        raise ValueError("Tokenizer returned an invalid input count")
    return count


def count_text(model, text):
    if not model.get("tokenize_endpoint"):
        return len(text.encode())
    return _token_count(
        model,
        {
            "model": model["model"],
            "prompt": text,
            "add_special_tokens": False,
        },
    )


def check_payload(model, payload):
    endpoint = model.get("tokenize_endpoint")
    if not endpoint:
        return None
    body = {
        k: payload[k]
        for k in ("model", "messages", "tools", "chat_template_kwargs")
        if k in payload
    }
    body["add_generation_prompt"] = True
    count = _token_count(model, body)
    output = payload.get("max_tokens", payload.get("max_completion_tokens"))
    if output != model["max_tokens"]:
        raise ValueError("Configured output allowance was changed before token check")
    margin = model.get("context_margin", 512)
    return {
        "input_tokens": count,
        "output_tokens": output,
        "margin": margin,
        "context_window": model["context_window"],
        "fits": count + output + margin <= model["context_window"],
    }
