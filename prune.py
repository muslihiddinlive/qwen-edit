"""Keep only Latin/Cyrillic (plus symbols, digits, bytes) tokens of a Qwen BPE tokenizer."""
import json
import sys
import unicodedata
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

SAMPLES = [
    "O\u02bbzbekiston Respublikasi \u2014 g\u02bbalaba, ma\u02bcno, o'quvchi.",
    "\u040e\u0437\u0431\u0435\u043a\u0438\u0441\u0442\u043e\u043d \u049b\u0438\u0448\u043b\u043e\u0493\u0438\u0434\u0430 \u04b3\u0430\u0432\u043e \u044f\u0445\u0448\u0438.",
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u043a\u0430\u043a \u0434\u0435\u043b\u0430?",
    "def add(a, b):\n    return a + b  # English comment",
]


def byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


DEC = byte_decoder()


def allowed_char(ch):
    if ch in "\u02bb\u02bc":
        return True
    kind = unicodedata.category(ch)[0]
    if kind == "M":
        return "\u0300" <= ch <= "\u036f"
    if kind != "L":
        return True
    return unicodedata.name(ch, "").startswith(("LATIN", "CYRILLIC"))


def allowed_token(tok):
    if any(c not in DEC for c in tok):
        return True
    text = bytes(DEC[c] for c in tok).decode("utf-8", errors="ignore")
    return all(allowed_char(c) for c in text)


def main(folder):
    d = Path(folder)
    before_tok = AutoTokenizer.from_pretrained(d)
    before = [before_tok.convert_ids_to_tokens(before_tok.encode(s, add_special_tokens=False)) for s in SAMPLES]

    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    raw = tj["model"]["merges"]
    pairs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in raw]
    parents = {}
    for a, b in pairs:
        parents.setdefault(a + b, (a, b))

    added = {t["content"]: t["id"] for t in tj["added_tokens"]}
    keep = {t for t in vocab if t in added or (len(t) == 1 and t in DEC) or allowed_token(t)}
    stack = list(keep)
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p in vocab and p not in keep:
                keep.add(p)
                stack.append(p)

    old_ids = {vocab[t]: t for t in keep}
    for content, i in added.items():
        old_ids[i] = content
    order = sorted(old_ids)
    remap = {old: new for new, old in enumerate(order)}
    size = len(order)
    print(f"vocab: {len(vocab) + len(added)} -> {size}")

    tj["model"]["vocab"] = {t: remap[i] for t, i in vocab.items() if t in keep}
    tj["model"]["merges"] = [
        m for m, (a, b) in zip(raw, pairs) if a in keep and b in keep and a + b in keep
    ]
    for t in tj["added_tokens"]:
        t["id"] = remap[t["id"]]

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k.endswith(("token_id", "token_ids")):
                    if isinstance(v, int):
                        node[k] = remap.get(v, v)
                    elif isinstance(v, list):
                        node[k] = [remap.get(x, x) for x in v]
                elif k == "vocab_size" and "hidden_size" in node and "depth" not in node:
                    node[k] = size
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    # special token processing for post_processor blocks
    post = json.dumps(tj.get("post_processor"))
    if '"ids"' in post:
        sys.exit("post_processor contains token ids; needs manual handling")

    (d / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    for name in ("config.json", "generation_config.json"):
        p = d / name
        if p.exists():
            cfg = json.loads(p.read_text())
            walk(cfg)
            p.write_text(json.dumps(cfg, indent=2))

    p = d / "tokenizer_config.json"
    cfg = json.loads(p.read_text())
    if "added_tokens_decoder" in cfg:
        cfg["added_tokens_decoder"] = {
            str(remap[int(k)]): v for k, v in cfg["added_tokens_decoder"].items() if int(k) in remap
        }
        p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    for stale in ("vocab.json", "merges.txt", "added_tokens.json"):
        (d / stale).unlink(missing_ok=True)

    index = torch.tensor(order, dtype=torch.long)
    found = 0
    for shard in sorted(d.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            meta = f.metadata()
            keys = list(f.keys())
            hit = [k for k in keys if k.endswith(("embed_tokens.weight", "lm_head.weight"))]
            if not hit:
                continue
            tensors = {k: f.get_tensor(k).clone() for k in keys}
        for k in hit:
            if int(index.max()) >= tensors[k].shape[0]:
                sys.exit(f"token id outside embedding {k}")
            tensors[k] = tensors[k].index_select(0, index).contiguous()
            found += 1
        save_file(tensors, str(shard) + ".tmp", metadata=meta)
        del tensors
        Path(str(shard) + ".tmp").replace(shard)
    if not found:
        sys.exit("embedding tensor not found")

    index_file = d / "model.safetensors.index.json"
    if index_file.exists():
        idx = json.loads(index_file.read_text())
        idx["metadata"].pop("total_size", None)
        index_file.write_text(json.dumps(idx, indent=2))

    after_tok = AutoTokenizer.from_pretrained(d)
    for s, old in zip(SAMPLES, before):
        ids = after_tok.encode(s, add_special_tokens=False)
        if after_tok.decode(ids) != s or after_tok.convert_ids_to_tokens(ids) != old:
            sys.exit(f"tokenizer check failed: {s!r}")
    print("tokenizer checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
