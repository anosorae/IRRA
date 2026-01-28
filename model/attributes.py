# -*- coding: utf-8 -*-
import re
from typing import List, Dict, Tuple

COLORS = [
    "black","white","red","blue","green","yellow","pink","purple","brown","gray","orange"
]
COLOR_SYNONYMS = {
    "black": {"black","dark","jet-black"},
    "white": {"white"},
    "red": {"red","reddish","crimson","maroon"},
    "blue": {"blue","navy","sky-blue"},
    "green": {"green"},
    "yellow": {"yellow"},
    "pink": {"pink"},
    "purple": {"purple","violet"},
    "brown": {"brown","khaki"},
    "gray": {"gray","grey","ash"},
    "orange": {"orange"},
}

ITEMS = [
    "shirt","t-shirt","jacket","coat","hoodie","sweater",
    "pants","jeans","shorts","skirt",
    "shoes","boots","hat","bag","glasses"
]
ITEM_SYNONYMS = {
    "shirt": {"shirt","blouse"},
    "t-shirt": {"t-shirt","tee"},
    "jacket": {"jacket"},
    "coat": {"coat","overcoat","trench"},
    "hoodie": {"hoodie"},
    "sweater": {"sweater","jumper","pullover"},
    "pants": {"pants","trousers"},
    "jeans": {"jeans","denim"},
    "shorts": {"shorts"},
    "skirt": {"skirt"},
    "shoes": {"shoes","sneakers"},
    "boots": {"boots"},
    "hat": {"hat","cap","beanie"},
    "bag": {"bag","backpack","handbag"},
    "glasses": {"glasses","sunglasses"},
}

POSITIONS = [
    "left","right","front","back","side","upper","lower"
]
POSITION_SYNONYMS = {
    "left": {"left","left-hand","left side","on the left"},
    "right": {"right","right-hand","right side","on the right"},
    "front": {"front"},
    "back": {"back","rear"},
    "side": {"side","profile"},
    "upper": {"upper","top"},
    "lower": {"lower","bottom"},
}

COLOR2IDX = {w: i for i, w in enumerate(COLORS)}
ITEM2IDX = {w: i for i, w in enumerate(ITEMS)}
POS2IDX   = {w: i for i, w in enumerate(POSITIONS)}

def _norm(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ")

def _match_token(token: str, vocab_map: Dict[str, set]) -> str:
    for canon, syns in vocab_map.items():
        if token in syns:
            return canon
    return ""

def parse_caption_pairs(text: str, window: int = 6) -> List[Dict[str, int]]:
    """
    从文本中解析若干属性三元组 (color, item, position) 的索引。
    规则（简化近邻匹配）：
      - item 为锚点；在其左右 window 范围内查找最近的 color 与 position。
      - 若某一维未出现，则该维记为 -1（训练时对该维不计损失）。
    返回：列表，���个元素为 {color_idx, item_idx, pos_idx}。
    """
    tokens = _norm(text)
    pairs = []
    for i, tok in enumerate(tokens):
        item = _match_token(tok, ITEM_SYNONYMS)
        if not item:
            continue
        # 查 color / position
        color_idx, pos_idx = -1, -1
        # 在近邻窗口内检索
        left = max(0, i - window)
        right = min(len(tokens), i + window + 1)
        # 先找颜色
        for j in range(left, right):
            c = _match_token(tokens[j], COLOR_SYNONYMS)
            if c:
                color_idx = COLOR2IDX[c]
                break
        # 再找位置
        for j in range(left, right):
            p = _match_token(tokens[j], POSITION_SYNONYMS)
            if p:
                pos_idx = POS2IDX[p]
                break
        pairs.append({
            "color_idx": color_idx,
            "item_idx": ITEM2IDX[item],
            "pos_idx": pos_idx,
        })
    return pairs

def build_pair_phrases(text: str, pairs: List[Dict[str,int]]) -> List[str]:
    """
    将三元组构造成可编码的短语，如：
      - 有 color+item："{color} {item}"
      - 仅 item："{item}"
      - 加位置："{position} {item}" 或 "{position} {color} {item}"
    """
    phrases = []
    for t in pairs:
        parts = []
        if t["pos_idx"] != -1:
            parts.append(POSITIONS[t["pos_idx"]])
        if t["color_idx"] != -1:
            parts.append(COLORS[t["color_idx"]])
        parts.append(ITEMS[t["item_idx"]])
        phrases.append(" ".join(parts))
    # 去重
    uniq = []
    seen = set()
    for p in phrases:
        if p not in seen:
            uniq.append(p); seen.add(p)
    return uniq