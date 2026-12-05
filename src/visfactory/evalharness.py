from __future__ import annotations
"""Model evaluation harness: run any OpenAI-compatible endpoint over the
dataset and score it.

Two modes:
- blind (text-only): question + choices with NO image. A task set that a
  strong text model can ace without seeing is leaking; the gap between a
  vision model and this blind baseline is the "did it actually look" delta.
- vision: image + question (OpenAI-style image_url content parts).
"""
import base64, json, os, time, urllib.request, collections

def load_tasks(dataset_dir, limit=None, families=None):
    tasks = []
    with open(os.path.join(dataset_dir, "tasks.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if families and r["family"] not in families:
                continue
            tasks.append(r)
    if limit:
        tasks = tasks[:limit]
    return tasks


def chat(base_url, api_key, model, messages, max_tokens=512, timeout=90, temperature=None):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        payload["temperature"] = temperature
    body = json.dumps(payload).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def prompt_for(task, with_image=False):
    letters = "ABCD"[:len(task["choices"])]
    lines = ["Answer the multiple-choice question about the image." if with_image
             else "Answer the multiple-choice question.",
             "", task["question"], ""]
    for i, c in enumerate(task["choices"]):
        lines.append(f"{letters[i]}. {c}")
    lines += ["", f"Reply with only the letter ({', '.join(letters)})."]
    text = "\n".join(lines)
    if not with_image:
        return [{"role": "user", "content": text}]
    img_b64 = base64.b64encode(open(os.path.join(DATASET_DIR, task["image"]), "rb").read()).decode()
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        {"type": "text", "text": text},
    ]}]


DATASET_DIR = "dataset"


def run_eval(name, base_url, api_key, model, tasks, with_image, sleep=0.3, log_path=None):
    logf = open(log_path, "w") if log_path else None
    rows = []
    for i, t in enumerate(tasks):
        letters = "ABCD"[:len(t["choices"])]
        try:
            resp = chat(base_url, api_key, model, prompt_for(t, with_image))
            msg = resp["choices"][0]["message"]
            text = (msg.get("content") or msg.get("reasoning") or "").strip()
        except Exception as e:
            text = f"__ERROR__ {e}"
        pred = None
        for ch in text[:8].upper():
            if ch in letters:
                pred = letters.index(ch)
                break
        correct = (pred == t["answer_index"])
        rows.append({"id": t["id"], "family": t["family"], "difficulty": t["difficulty"],
                     "pred": (letters[pred] if pred is not None else None),
                     "gold": letters[t["answer_index"]], "correct": correct, "raw": text[:60]})
        if logf:
            logf.write(json.dumps(rows[-1]) + "\n"); logf.flush()
        time.sleep(sleep)
    if logf:
        logf.close()
    return summarize(name, rows)


def summarize(name, rows):
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / max(1, n)
    by_fam = {}
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        by_fam[fam] = {"n": len(sub), "acc": round(sum(r["correct"] for r in sub) / len(sub), 4)}
    by_diff = {}
    for diff in ("easy", "medium", "hard"):
        sub = [r for r in rows if r["difficulty"] == diff]
        if sub:
            by_diff[diff] = round(sum(r["correct"] for r in sub) / len(sub), 4)
    errors = sum(1 for r in rows if r["pred"] is None)
    return {"model": name, "n": n, "accuracy": round(acc, 4), "by_family": by_fam,
            "by_difficulty": by_diff, "unparseable": errors,
            "chance": round(1.0 / 4, 4)}


def run_eval_parallel(name, base_url, api_key, model, tasks, with_image, workers=8, log_path=None):
    """Threaded variant of run_eval for time-boxed runs."""
    import concurrent.futures, threading
    rows = []
    lock = threading.Lock()
    logf = open(log_path, "w") if log_path else None

    def one(t):
        try:
            msgs = prompt_for(t, with_image=with_image)
            out = chat(base_url, api_key, model, msgs, temperature=1.0)
            text = (out["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:
            text = f"__ERROR__ {e}"
        pred = _letter_from(text, len(t["choices"]))
        row = {"id": t["id"], "family": t["family"], "difficulty": t["difficulty"],
               "pred": pred, "gold": "ABCD"[t["answer_index"]], "correct": pred == "ABCD"[t["answer_index"]],
               "raw": text[:300]}
        with lock:
            rows.append(row)
            if logf:
                logf.write(json.dumps(row) + "\n"); logf.flush()
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, tasks))
    if logf:
        logf.close()
    acc = sum(r["correct"] for r in rows) / max(1, len(rows))
    by_family = collections.defaultdict(list)
    by_diff = collections.defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r["correct"])
        by_diff[r["difficulty"]].append(r["correct"])
    summary = {"model": name, "n": len(rows), "accuracy": round(acc, 4),
               "by_family": {k: {"n": len(v), "acc": round(sum(v)/len(v), 4)} for k, v in sorted(by_family.items())},
               "by_difficulty": {k: round(sum(v)/len(v), 4) for k, v in sorted(by_diff.items())},
               "unparseable": sum(1 for r in rows if r["pred"] is None),
               "chance": 0.25}
    return summary, rows


def _letter_from(text, n_choices):
    if not text or text.startswith("__ERROR__"):
        return None
    t = text.strip().upper()
    letters = "ABCD"[:n_choices]
    for ch in t[:3]:
        if ch in letters:
            return ch
    for ch in letters:
        if ch in t:
            return ch
    return None
