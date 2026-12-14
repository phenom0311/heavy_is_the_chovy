"""Local CLIP ViT-B/32 inference for coarse, editable areas of interest.

Only fixed lowercase ASCII prompts are tokenized. No camera frames, names or
user text are passed to the text encoder. The web server never downloads weights.
"""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

UNKNOWN = "미분류"
BACKGROUND = "_background"
PROMPTS = {
    "식음료": ("a bottle of soda", "a drink can", "packaged food", "a cup of coffee", "a plate of food", "fresh fruit", "a snack bag"),
    "생활용품": ("a cosmetic product", "a kitchen utensil", "a small household object", "a pencil", "a pen", "a mug", "a water bottle"),
    "패션·잡화": ("an item of clothing", "a handbag", "a pair of shoes", "a hat", "a backpack"),
    "상품": ("a box of merchandise", "a product for sale", "a group of grocery products", "a toy", "a product package"),
    "안내물": ("a printed poster", "an advertising sign", "a paper brochure", "a supermarket shelf price label", "a price tag with numbers", "a paper notebook",
            "a document with text", "a banner with a logo", "a book"),
    "화면·기기": ("a computer monitor", "a laptop computer", "a computer keyboard", "a digital screen",
              "a television", "a mobile phone", "an electronic device", "a computer mouse",
              "a laptop keyboard and trackpad", "a laptop with a black keyboard"),
    "가구·시설": ("a display rack", "a shop shelf", "a retail display stand", "a display cabinet",
               "a desk", "a chair", "a table", "a sofa", "a bench", "a counter"),
    "전시·장식": ("a work of art", "a statue", "a scale model", "a decorative object", "a painting", "a framed picture"),
    "식물": ("a potted plant", "a tree", "flowers", "green leaves"),
    "출입구": ("an entrance", "a door", "a doorway", "a turnstile"),
    BACKGROUND: ("a blank wall", "a wood grain texture", "the empty space between two products", "an empty shelf", "the floor", "a ceiling", "an empty corner", "a window",
                 "a person", "a human face", "a human hand", "a crumpled piece of paper", "a shadow", "a blurry background"),
}
CATEGORIES = [k for k in PROMPTS if k != BACKGROUND] + [UNKNOWN]
MODEL_DIR = Path(os.environ.get("HF_HOME", Path(__file__).resolve().parents[2] / "models" / "hf")).parent / "clip-vit-b32"


def available():
    return all((MODEL_DIR / name).is_file() for name in ("pytorch_model.bin", "vocab.json", "merges.txt"))


def _tokens(folder, phrases):
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf8"))
    lines = (folder / "merges.txt").read_text(encoding="utf8").splitlines()[1:]
    ranks = {tuple(line.split()): i for i, line in enumerate(lines)}

    @lru_cache(None)
    def word_ids(word):
        pieces = [*word[:-1], word[-1] + "</w>"]
        while len(pieces) > 1:
            pairs = zip(pieces, pieces[1:])
            rank, first = min(((ranks[p], p) for p in pairs if p in ranks), default=(None, None))
            if rank is None:
                break
            merged, i = [], 0
            while i < len(pieces):
                if tuple(pieces[i:i+2]) == first:
                    merged.append("".join(first))
                    i += 2
                else:
                    merged.append(pieces[i])
                    i += 1
            pieces = merged
        return [vocab[piece] for piece in pieces]

    seq = [[49406, *(i for w in phrase.split() for i in word_ids(w)), 49407] for phrase in phrases]
    width = max(map(len, seq))
    return torch.tensor([s + [0] * (width - len(s)) for s in seq])


class AreaClassifier:
    """Minimal forward path for the pinned HF OpenAI checkpoint using installed PyTorch."""
    def __init__(self, folder):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        raw = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.weights = {k: v.to(device=self.device, dtype=self.dtype) for k, v in raw.items()}
        phrases = [p for group in PROMPTS.values() for p in group]
        prompts = [prefix + p for prefix in ("a photo of ", "a close up photo of ") for p in phrases]
        ids = _tokens(folder, prompts).to(self.device)
        x = F.embedding(ids, self.weights["text_model.embeddings.token_embedding.weight"])
        x = x + self.weights["text_model.embeddings.position_embedding.weight"][:x.size(1)]
        x = self._encoder(x, "text_model", causal=True)
        x = self._norm(x, "text_model.final_layer_norm")
        x = x[torch.arange(len(x), device=self.device), ids.argmax(1)]
        x = F.normalize(F.linear(x, self.weights["text_projection.weight"]).float())
        self.text = F.normalize(x.reshape(2, len(phrases), -1).mean(0))
        self.weights = {k: v for k, v in self.weights.items() if k.startswith("vis")}

    def _linear(self, x, name):
        return F.linear(x, self.weights[name + ".weight"], self.weights[name + ".bias"])

    def _norm(self, x, name):
        return F.layer_norm(x, (x.size(-1),), self.weights[name + ".weight"], self.weights[name + ".bias"])

    def _encoder(self, x, tower, causal=False):
        n, length, dim = x.shape
        for i in range(12):
            layer = f"{tower}.encoder.layers.{i}."
            a = self._norm(x, layer + "layer_norm1")
            qkv = [self._linear(a, layer + "self_attn." + k + "_proj")
                   .reshape(n, length, dim // 64, 64).transpose(1, 2) for k in "qkv"]
            a = F.scaled_dot_product_attention(*qkv, is_causal=causal)
            x = x + self._linear(a.transpose(1, 2).reshape(n, length, dim), layer + "self_attn.out_proj")
            a = self._linear(self._norm(x, layer + "layer_norm2"), layer + "mlp.fc1")
            x = x + self._linear(a * torch.sigmoid(1.702 * a), layer + "mlp.fc2")
        return x

    def encode(self, crops):
        images = np.stack([np.asarray(ImageOps.pad(Image.fromarray(im), (224, 224),
                           method=Image.Resampling.BICUBIC, color=(123, 117, 104))) for im in crops])
        x = torch.as_tensor(images, device=self.device).float() / 255
        x = (x - x.new_tensor([.48145466, .4578275, .40821073])) / x.new_tensor([.26862954, .26130258, .27577711])
        w = self.weights
        prefix = "vision_model.embeddings."
        x = F.conv2d(x.permute(0, 3, 1, 2).to(self.dtype), w[prefix + "patch_embedding.weight"], stride=32)
        x = torch.cat([w[prefix + "class_embedding"].expand(len(crops), 1, -1), x.flatten(2).transpose(1, 2)], 1)
        x = self._norm(x + w[prefix + "position_embedding.weight"], "vision_model.pre_layrnorm")
        x = self._encoder(x, "vision_model")
        x = self._norm(x[:, 0], "vision_model.post_layernorm")
        return F.normalize(F.linear(x, w["visual_projection.weight"]).float())

    @torch.inference_mode()
    def predict(self, crops):
        result = []
        for start in range(0, len(crops), 24):
            features = self.encode(crops[start:start + 24])
            similarity = features @ self.text.T
            groups = similarity.split([len(group) for group in PROMPTS.values()], dim=1)
            scores = torch.stack([g.amax(dim=1) for g in groups], dim=1)
            top, labels = scores.topk(3, dim=1)
            for (best, second, _), indices, vector in zip(top.tolist(), labels.tolist(), features.cpu().numpy()):
                options = [list(PROMPTS)[i] for i in indices]
                category = options[0]
                # Contrast is a ranking signal, not a calibrated probability.
                if category != BACKGROUND and (best < .19 or best - second < .009):
                    category = UNKNOWN
                result.append((category, round(best - second, 4), vector, [k for k in options if k != BACKGROUND]))
        return result


@lru_cache(maxsize=1)
@torch.inference_mode()
def classifier():
    return AreaClassifier(MODEL_DIR)
