"""Convert the SentencePiece tokenizer to tokenizer.json (for the Rust `tokenizers` crate) and check the ids match.

    uv run python -I scripts/export_tokenizer.py   # -> onnx/tokenizer.json
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))

import sentencepiece as spm  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.implementations import SentencePieceUnigramTokenizer  # noqa: E402

SPM = HERE / "vendor" / "tokenizer.model"
OUT = HERE / "onnx" / "tokenizer.json"

from sentencepiece import sentencepiece_model_pb2  # noqa: E402

sys.modules["sentencepiece_model_pb2"] = sentencepiece_model_pb2  # where from_spm looks for it
sp = spm.SentencePieceProcessor(model_file=str(SPM))
tok = SentencePieceUnigramTokenizer.from_spm(str(SPM))
spec = json.loads(tok.to_str())
spec["normalizer"] = None  # SentencePiece here keeps repeated spaces (remove_extra_whitespaces: false)
OUT.write_text(json.dumps(spec, ensure_ascii=False))
tok = Tokenizer.from_file(str(OUT))

from samples_selected import LINES  # noqa: E402

texts = list(LINES.values()) + [
    "<happy> Good news, the build passed on the first try! [laugh].",
    "        Short one.", "[clear_throat] Right.", "<whisper>x", "It's 3:45 p.m. -- $12.50, 100% (maybe).",
    "Café naïve résumé — “quotes” ‘single’ …", "Numbers 1234567890 and e-mail a.b@c.de", "  double  spaces  ",
]
rng = random.Random(0)
words = " ".join(texts).split()
for _ in range(500):
    texts.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 25))))
bad = [(t, sp.encode(t), tok.encode(t).ids) for t in texts if sp.encode(t) != tok.encode(t).ids]
print(f"{len(texts) - len(bad)}/{len(texts)} identical")
for t, a, b in bad[:5]:
    print(json.dumps(t), a, b)
print("vocab", tok.get_vocab_size(), sp.vocab_size())
