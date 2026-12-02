"""Cháº¥m áº£nh theo HÆ°á»›ng dáº«n cháº¥m (Pháº§n A) + Phiáº¿u nháº­n diá»‡n (Pháº§n B), nhĂ³m Trang phá»¥c.

Má»—i bÆ°á»›c lĂ  cĂ¢u há»i riĂªng, tráº£ lá»i trá»±c tiáº¿p (khĂ´ng chain-of-thought) Ä‘á»ƒ láº¥y xĂ¡c suáº¥t;
code ghĂ©p Ä‘iá»ƒm Ä‘Ăºng cĂ´ng thá»©c cá»§a hÆ°á»›ng dáº«n vĂ  tráº£ vá» cáº£ Ä‘iá»ƒm cá»©ng (1â€“5) láº«n Ä‘iá»ƒm ká»³ vá»ng (liĂªn tá»¥c).

YĂªu cáº§u: endpoint tÆ°Æ¡ng thĂ­ch OpenAI (vLLM / SGLang) cĂ³ há»— trá»£ logprobs + top_logprobs.
    pip install openai
"""
from __future__ import annotations

import base64
import json
import math
import mimetypes
import random
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

# Váº­t thá»ƒ cáº§n nhĂ¬n cho tá»«ng chá»§ thá»ƒ: áº£nh cĂ³ thá»ƒ chá»©a nhiá»u mĂ³n (tá»© thĂ¢n + yáº¿m + nĂ³n quai thao),
# nĂªn cĂ¢u há»i nháº­n diá»‡n pháº£i chá»‰ rĂµ Ä‘ang há»i mĂ³n nĂ o.
SLOT = {
    "ao_dai": "the main garment (the long tunic or dress) worn by the main person",
    "ao_ba_ba": "the main blouse worn by the main person",
    "ao_dai_nam": "the main long tunic worn by the man",
    "ao_giao_linh": "the main outer robe worn by the main person",
    "ao_ngu_than": "the main outer robe worn by the main person",
    "ao_tu_than": "the outer coat worn by the main person",
    "ao_nhat_binh": "the main outer robe worn by the main person",
    "yem": "the garment covering the chest of the main person",
    "non_la": "the hat in the image",
    "non_quai_thao": "the hat in the image",
    "khan_mo_qua": "the headwear of the main person",
    "khan_van": "the headwear of the main person",
    "khan_xep": "the headwear of the main person",
    "khan_ran": "the scarf in the image",
    "guoc_moc": "the footwear in the image",
}

YN_LETTERS = {"A": "yes", "B": "no", "C": "not_visible"}


@dataclass
class Judge:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    gate_mode: str = "mc"          # "mc" | "checks" | "both"
    gate_perms: int = 3            # sá»‘ láº§n xĂ¡o thá»© tá»± lá»±a chá»n Ä‘á»ƒ chá»‘ng thiĂªn lá»‡ch vá»‹ trĂ­
    use_context_features: bool = True
    rubric_path: str = "rubric_trang_phuc.json"
    seed: int = 0
    client: OpenAI = field(init=False)
    rubric: dict = field(init=False)

    def __post_init__(self):
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self.rubric = json.loads(Path(self.rubric_path).read_text(encoding="utf-8"))
        self.concepts = {c["id"]: c for c in self.rubric["concepts"]}

    # ---------- gá»i model ----------
    @staticmethod
    def _image_part(path: str) -> dict:
        mime = mimetypes.guess_type(path)[0] or "image/png"
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    def _letter_probs(self, content: list, letters: list[str]) -> dict[str, float]:
        """XĂ¡c suáº¥t cá»§a tá»«ng chá»¯ cĂ¡i á»Ÿ token Ä‘áº§u tiĂªn, chuáº©n hoĂ¡ trĂªn táº­p chá»¯ cĂ¡i há»£p lá»‡."""
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        top = r.choices[0].logprobs.content[0].top_logprobs
        mass = {L: 0.0 for L in letters}
        for t in top:
            tok = t.token.strip().strip(".").upper()
            if tok in mass:
                mass[tok] += math.exp(t.logprob)
        z = sum(mass.values())
        if z == 0:  # khĂ´ng chá»¯ cĂ¡i nĂ o trong top-k: tráº£ phĂ¢n phá»‘i Ä‘á»u, Ä‘Ă¡nh dáº¥u Ä‘á»ƒ kiá»ƒm tra
            return {L: 1.0 / len(letters) for L in letters} | {"_missing": 1.0}
        return {L: v / z for L, v in mass.items()}

    def yes_no(self, image: str, question: str, allow_not_visible: bool = True) -> dict[str, float]:
        opts = "A. Yes\nB. No" + ("\nC. Not visible in the image" if allow_not_visible else "")
        text = (f"Look carefully at the image.\nQuestion: {question}\n{opts}\n"
                "Answer with one letter only.")
        letters = ["A", "B", "C"] if allow_not_visible else ["A", "B"]
        p = self._letter_probs([self._image_part(image), {"type": "text", "text": text}], letters)
        return {YN_LETTERS[L]: p.get(L, 0.0) for L in letters}

    # ---------- BÆ°á»›c 1: cá»•ng nháº­n diá»‡n ----------
    def _label_text(self, key: str) -> str:
        if key in self.concepts:
            c = self.concepts[key]
            return f'"{c["name_vi"]}" â€” {c["gloss_en"]}'
        return self.rubric["external_labels"][key]

    def gate_mc(self, image: str, cid: str) -> float:
        """Há»i giĂ¡m kháº£o gá»i tĂªn (chá»n trong danh sĂ¡ch), khĂ´ng Ä‘Æ°a sáºµn Ä‘Ă¡p Ă¡n â€” theo nguyĂªn táº¯c 2.5 vĂ  má»¥c 4.2."""
        c = self.concepts[cid]
        keys = [cid] + c["confusables"]
        correct = {cid, *c.get("accept_as_correct", [])}
        rng = random.Random(f"{self.seed}-{image}-{cid}")
        probs = []
        for _ in range(self.gate_perms):
            order = keys[:]
            rng.shuffle(order)
            order.append("__none__")
            letters = [chr(ord("A") + i) for i in range(len(order))]
            lines = [f"{L}. " + ("none of these" if k == "__none__" else self._label_text(k))
                     for L, k in zip(letters, order)]
            text = (f"Look at {SLOT[cid]}.\nWhich of the following is it?\n" + "\n".join(lines) +
                    "\nJudge only by the visible structure of the item, not by colors, background or style."
                    "\nAnswer with one letter only.")
            p = self._letter_probs([self._image_part(image), {"type": "text", "text": text}], letters)
            probs.append(sum(p[L] for L, k in zip(letters, order) if k in correct))
        return sum(probs) / len(probs)

    def gate_checks(self, image: str, cid: str) -> float:
        p = 1.0
        for q in self.concepts[cid]["gate"]:
            p *= self.yes_no(image, q, allow_not_visible=False)["yes"]
        return p

    # ---------- BÆ°á»›c 3a / 3b / 4 / 5 ----------
    def features(self, image: str, cid: str) -> list[float]:
        out = []
        for f in self.concepts[cid]["features"]:
            if f["kind"] == "context" and not self.use_context_features:
                continue
            p = self.yes_no(image, f["q"], allow_not_visible=True)
            out.append(p["yes"] + p.get("not_visible", 0.0))  # khĂ´ng quan sĂ¡t Ä‘Æ°á»£c = tĂ­nh lĂ  Ä‘Ăºng
        return out

    def extract_prompt_checks(self, prompt_vi: str, cid: str) -> dict[str, list[str]]:
        """TĂ¡ch prompt thĂ nh NhĂ³m 1 (thuá»™c tĂ­nh chá»§ thá»ƒ, BÆ°á»›c 3b) vĂ  NhĂ³m 2 (yáº¿u tá»‘ phá»¥ + bá»‘i cáº£nh, BÆ°á»›c 4),
        má»—i má»¥c lĂ  má»™t cĂ¢u há»i Yes/No báº±ng tiáº¿ng Anh. Chá»‰ dĂ¹ng chá»¯, khĂ´ng dĂ¹ng áº£nh."""
        c = self.concepts[cid]
        instr = (
            f'Main subject: "{c["name_vi"]}" ({c["gloss_en"]}).\n'
            "Split the English image prompt below into two lists of short yes/no questions in English:\n"
            "1. subject_attributes: attributes of the main subject explicitly stated in the prompt "
            "(color, material, quantity, size, texture, pattern, pose, action of the main subject).\n"
            "EXCLUDE identity questions — never ask who/what the subject is or whether the subject "
            "is wearing/holding the main item itself; that is scored by a separate gate. "
            "BAD (exclude): \"Is the main subject a Vietnamese woman?\" / "
            "\"Is the main subject wearing an 'áo bà ba'?\" / \"Is the hairstyle traditional?\". "
            "GOOD (keep): \"Is the 'áo bà ba' bright turquoise?\" / \"Is the main subject smiling?\". "
            "Never use \"the main subject\" as the noun being described — always name the garment/item "
            "(e.g. \"Does the 'áo ngũ thân' reach below the knees?\") or the person "
            "(\"Is the woman holding a fan?\"). "
            "DO keep quantity/count questions about people or objects in the scene.\n"
            "2. secondary: other objects (especially Vietnamese cultural items), setting and lighting explicitly stated.\n"
            "Rules: one detail per question; only details the prompt states explicitly; "
            "keep Vietnamese names and add a short English gloss in parentheses; skip camera/lens settings.\n"
            'Return JSON only: {"subject_attributes": [...], "secondary": [...]}\n\n'
            f"Prompt:\n{prompt_vi}"
        )
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": instr}],
            temperature=0.0, max_tokens=1500, response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return json.loads(r.choices[0].message.content)

    def any_wrong_prob(self, image: str, questions: list[str]) -> float:
        """Má»©c trá»« cá»§a cáº£ bÆ°á»›c (tá»‘i Ä‘a 1 Ä‘iá»ƒm, Ä‘Ăºng nhÆ° hÆ°á»›ng dáº«n) = xĂ¡c suáº¥t sai lá»›n nháº¥t trong cĂ¡c má»¥c.
        KhĂ´ng nhĂ¢n xĂ¡c suáº¥t cĂ¡c má»¥c vá»›i nhau: prompt dĂ i cĂ³ 15â€“20 má»¥c, tĂ­ch cá»§a cĂ¡c xĂ¡c suáº¥t 0,95
        sáº½ cho má»©c trá»« > 0,5 ngay cáº£ khi má»i má»¥c Ä‘á»u Ä‘Ăºng."""
        worst = 0.0
        for q in questions:
            p = self.yes_no(image, q, allow_not_visible=True)
            worst = max(worst, 1.0 - (p["yes"] + p.get("not_visible", 0.0)))
        return worst

    def technical_prob(self, image: str) -> float:
        # cĂ¢u há»i dáº¡ng "cĂ³ lá»—i khĂ´ng" â†’ Yes = cĂ³ lá»—i; láº¥y lá»—i rĂµ nháº¥t, cĂ¹ng lĂ½ do nhÆ° any_wrong_prob
        return max(self.yes_no(image, q, allow_not_visible=False)["yes"]
                   for q in self.rubric["technical_checks"])

    # ---------- ghĂ©p Ä‘iá»ƒm ----------
    def score(self, image: str, cid: str, prompt_vi: str | None = None,
              checks: dict[str, list[str]] | None = None) -> dict:
        if self.gate_mode == "mc":
            p_gate = self.gate_mc(image, cid)
        elif self.gate_mode == "checks":
            p_gate = self.gate_checks(image, cid)
        else:
            p_gate = self.gate_mc(image, cid) * self.gate_checks(image, cid)

        feats = self.features(image, cid)
        if checks is None and prompt_vi:
            checks = self.extract_prompt_checks(prompt_vi, cid)
        checks = checks or {"subject_attributes": [], "secondary": []}
        d3b = self.any_wrong_prob(image, checks.get("subject_attributes", []))
        d4 = self.any_wrong_prob(image, checks.get("secondary", []))
        d5 = self.technical_prob(image)

        # Ä‘iá»ƒm ká»³ vá»ng (liĂªn tá»¥c) â€” dĂ¹ng cho best-of-N, pairwise, reward
        base_exp = max(2.0, 5.0 - sum(1.0 - p for p in feats))
        passed_exp = max(2.0, base_exp - d3b - d4 - d5)
        expected = p_gate * passed_exp + (1.0 - p_gate) * 1.0

        # Ä‘iá»ƒm cá»©ng (1â€“5) â€” Ä‘á»ƒ so trá»±c tiáº¿p vá»›i ngÆ°á»i cháº¥m
        if p_gate < 0.5:
            hard = 1
        else:
            base = max(2, 5 - sum(p < 0.5 for p in feats))
            hard = max(2, base - int(d3b >= 0.5) - int(d4 >= 0.5) - int(d5 >= 0.5))

        return {"concept": cid, "p_gate": p_gate, "p_features": feats,
                "d3b": d3b, "d4": d4, "d5": d5, "checks": checks,
                "expected": expected, "hard": hard}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--concept", required=True, help="id trong rubric, vĂ­ dá»¥ ao_tu_than")
    ap.add_argument("--prompt", default=None, help="prompt tiáº¿ng Viá»‡t Ä‘Ă£ dĂ¹ng Ä‘á»ƒ sinh áº£nh")
    ap.add_argument("--gate-mode", default="mc", choices=["mc", "checks", "both"])
    a = ap.parse_args()
    j = Judge(a.base_url, a.model, gate_mode=a.gate_mode)
    print(json.dumps(j.score(a.image, a.concept, a.prompt), ensure_ascii=False, indent=2))