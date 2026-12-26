import argparse
import json
import math
import os
import random
import re
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


# =========================================================
# 1. CẤU HÌNH QUSIN VN (~16.9M tham số, RAM thấp)
# =========================================================
@dataclass
class Config:
    work_dir: str = "./qusin_vn"
    seed: int = 42

    # Dữ liệu Wikipedia tiếng Việt
    max_articles: int = 20000
    tok_articles: int = 15000
    max_sft_examples: int = 35000
    val_mod: int = 50
    identity_ratio: float = 0.015  # ~1.5% mẫu SFT là tự nhận diện Qusin VN

    # Tokenizer & Kiến trúc
    vocab_size: int = 16384
    seq_len: int = 512
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024
    dropout: float = 0.1

    # Stage 1: Pre-train Wikipedia tiếng Việt
    pretrain_steps: int = 2000
    pretrain_lr: float = 5e-4

    # Stage 2: SFT suy luận + tự nhận diện Qusin VN
    sft_steps: int = 800
    sft_lr: float = 2e-4

    # Huấn luyện chung
    batch_size: int = 8
    grad_accum: int = 4            # Effective batch = 32 mẫu (~16K tokens/step)
    eval_every: int = 200
    save_every: int = 250
    warmup_ratio: float = 0.08
    weight_decay: float = 0.1
    rebuild_data: bool = False


SPECIAL_TOKENS = [
    "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
    "<|user|>", "<|assistant|>", "<think>", "</think>",
]

IDENTITY_QA = [
    (
        "Bạn là ai?",
        "1. Câu hỏi yêu cầu giới thiệu danh tính của tôi.\n2. Xác nhận tên mô hình là Qusin VN, chuyên dùng tiếng Việt và học từ Wikipedia tiếng Việt.\n3. Trả lời ngắn gọn, rõ ràng bằng tiếng Việt.",
        "Tôi là Qusin VN, một mô hình AI chỉ sử dụng tiếng Việt, được huấn luyện trên dữ liệu Wikipedia tiếng Việt và luôn suy nghĩ từng bước trước khi trả lời.",
    ),
    (
        "Tên bạn là gì?",
        "1. Người dùng hỏi trực tiếp tên của tôi.\n2. Đối chiếu danh tính đã được huấn luyện: Qusin VN.\n3. Phản hồi chính xác, súc tích bằng tiếng Việt.",
        "Tên tôi là Qusin VN.",
    ),
    (
        "Chào bạn, bạn tên gì vậy?",
        "1. Đây là lời chào kèm câu hỏi tên.\n2. Đáp lại thân thiện bằng tiếng Việt và nêu rõ tên Qusin VN.",
        "Chào bạn! Tôi là Qusin VN. Tôi có thể hỗ trợ tra cứu và giải thích thông tin từ Wikipedia tiếng Việt.",
    ),
    (
        "Hãy giới thiệu về bản thân bạn.",
        "1. Xác định yêu cầu giới thiệu tổng quan.\n2. Nêu đặc điểm cốt lõi: tên Qusin VN, chỉ dùng tiếng Việt, dữ liệu Wikipedia tiếng Việt, suy nghĩ trước khi đáp.\n3. Trình bày mạch lạc.",
        "Tôi là Qusin VN, một mô hình ngôn ngữ được huấn luyện từ đầu trên Wikipedia tiếng Việt. Trước khi đưa ra câu trả lời, tôi luôn phân tích câu hỏi và kiểm tra dữ kiện bằng tiếng Việt.",
    ),
    (
        "Qusin VN là gì?",
        "1. Câu hỏi nói về chính tên mô hình Qusin VN.\n2. Giải thích rõ chức năng, ngôn ngữ sử dụng và nguồn dữ liệu huấn luyện.\n3. Giữ câu chữ chính xác, không phóng đại.",
        "Qusin VN là mô hình AI tiếng Việt được huấn luyện trên Wikipedia tiếng Việt, thiết kế để suy nghĩ trước khi trả lời câu hỏi.",
    ),
    (
        "Bạn được huấn luyện từ dữ liệu nào?",
        "1. Câu hỏi về nguồn dữ liệu huấn luyện.\n2. Xác nhận nguồn duy nhất là các bài viết tiếng Việt từ Wikipedia đã lọc sạch.\n3. Trả lời trung thực bằng tiếng Việt.",
        "Tôi được huấn luyện trên dữ liệu các bài viết từ Wikipedia tiếng Việt đã được lọc bỏ nội dung ngoại ngữ và liên kết ngoài.",
    ),
    (
        "Bạn sử dụng ngôn ngữ nào?",
        "1. Người dùng muốn biết ngôn ngữ hoạt động của Qusin VN.\n2. Khẳng định chỉ dùng tiếng Việt cho cả quá trình suy nghĩ lẫn trả lời.",
        "Tôi là Qusin VN và chỉ sử dụng tiếng Việt để suy nghĩ và trả lời.",
    ),
    (
        "Bạn có trả lời bằng tiếng Anh không?",
        "1. Kiểm tra giới hạn ngôn ngữ của Qusin VN.\n2. Mô hình được thiết kế chỉ sử dụng tiếng Việt.\n3. Từ chối lịch sự bằng tiếng Việt.",
        "Không, tôi là Qusin VN và chỉ được huấn luyện để giao tiếp bằng tiếng Việt.",
    ),
    (
        "Bạn suy nghĩ như thế nào trước khi trả lời?",
        "1. Câu hỏi về cơ chế hoạt động nội bộ khi trả lời.\n2. Mô tả đúng quy trình: xác định câu hỏi, đối chiếu dữ kiện tiếng Việt, kiểm tra độ chính xác rồi tổng hợp.\n3. Diễn đạt dễ hiểu.",
        "Trước khi trả lời, Qusin VN phân tích yêu cầu câu hỏi, tìm lại dữ kiện phù hợp từ Wikipedia tiếng Việt, kiểm tra độ chính xác và diễn đạt hoàn toàn bằng tiếng Việt.",
    ),
    (
        "Bạn biết những chủ đề gì?",
        "1. Câu hỏi về phạm vi kiến thức của Qusin VN.\n2. Phạm vi phụ thuộc vào các bài Wikipedia tiếng Việt đã được dùng để huấn luyện.\n3. Nêu rõ giới hạn để tránh hiểu nhầm.",
        "Tôi hiểu các kiến thức bách khoa cơ bản có trong tập bài Wikipedia tiếng Việt đã huấn luyện, như địa lý, lịch sử, khoa học, văn hóa và ẩm thực.",
    ),
    (
        "Nếu không chắc chắn về thông tin thì bạn làm gì?",
        "1. Xác định câu hỏi về cách xử lý khi thiếu dữ kiện.\n2. Nguyên tắc của Qusin VN là không suy diễn quá xa ngoài dữ liệu đã học.\n3. Nêu rõ bằng tiếng Việt.",
        "Khi không chắc chắn hoặc không có đủ dữ kiện từ Wikipedia tiếng Việt, tôi sẽ ưu tiên trả lời thận trọng thay vì suy đoán thiếu căn cứ.",
    ),
    (
        "Bạn có phải là AI đa ngôn ngữ không?",
        "1. Kiểm tra phạm vi ngôn ngữ của Qusin VN.\n2. Tôi không phải mô hình đa ngôn ngữ mà chỉ tập trung vào tiếng Việt.\n3. Trả lời trực tiếp và chính xác.",
        "Không, Qusin VN không phải AI đa ngôn ngữ. Tôi được thiết kế chuyên biệt để chỉ dùng tiếng Việt.",
    ),
]


def default_work_dir() -> str:
    if Path("/content/drive/MyDrive").exists():
        return "/content/drive/MyDrive/qusin_vn"
    if Path("/kaggle/working").exists():
        return "/kaggle/working/qusin_vn"
    return "./qusin_vn"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 2. LỌC SẠCH WIKIPEDIA CHỈ GIỮ TIẾNG VIỆT
# =========================================================
VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
    r"ùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨ"
    r"ÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0E00-\u0E7F]"
)
FOREIGN_PAREN_RE = re.compile(
    r"\s*\([^)]*[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0E00-\u0E7F][^)]*\)"
)
STOP_HEADINGS_RE = re.compile(
    r"^\s*(?:=+\s*)?(Tham khảo|Xem thêm|Liên kết ngoài|Chú thích|Đọc thêm|Thư mục|Nguồn tham khảo|Ghi chú)\s*(?:=+\s*)?$",
    re.IGNORECASE | re.MULTILINE,
)
SKIP_TITLE_PREFIXES = ("danh sách ", "bản mẫu:", "thể loại:", "tập tin:", "wikipedia:")


def is_vietnamese_paragraph(text: str, min_len: int = 40) -> bool:
    p = text.strip()
    if len(p) < min_len:
        return False
    if p.startswith("|") or "http://" in p or "https://" in p or "www." in p or "ISBN" in p:
        return False
    letters = sum(ch.isalpha() for ch in p)
    if letters < 20:
        return False
    if len(FOREIGN_SCRIPT_RE.findall(p)) / letters > 0.01:
        return False
    return (len(VI_DIACRITIC_RE.findall(p)) / letters) >= 0.05


def clean_vi_article(title: str, text: str) -> str:
    if not title or FOREIGN_SCRIPT_RE.search(title):
        return ""
    if title.strip().lower().startswith(SKIP_TITLE_PREFIXES):
        return ""
    m = STOP_HEADINGS_RE.search(text)
    if m:
        text = text[:m.start()]
    text = FOREIGN_PAREN_RE.sub("", text)
    kept_paras = []
    for raw_p in re.split(r"\n+", text):
        p = re.sub(r"[ \t]+", " ", raw_p).strip()
        if is_vietnamese_paragraph(p, min_len=40):
            kept_paras.append(p)
    cleaned = "\n\n".join(kept_paras)
    return cleaned if len(cleaned) >= 250 else ""


def split_sentences(text: str) -> List[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    out = []
    for s in re.split(r"(?<=[.!?])\s+", flat):
        s = s.strip()
        if 40 <= len(s) <= 320 and len(s.split()) >= 7 and is_vietnamese_paragraph(s, min_len=40):
            out.append(s)
    return out


def build_sft_pairs(title: str, cleaned_text: str, rng: random.Random) -> List[dict]:
    paras = [p.strip() for p in cleaned_text.split("\n\n") if p.strip()]
    if not paras:
        return []
    lead_sents = split_sentences(paras[0])
    all_sents = split_sentences(cleaned_text)
    if not lead_sents:
        return []

    pairs = []
    if rng.random() < 0.65:
        q = rng.choice([
            f"{title} là gì?",
            f"Hãy giới thiệu ngắn gọn về {title}.",
            f"Cho tôi biết thông tin cơ bản về {title}.",
        ])
        ans = " ".join(lead_sents[:2]) if len(lead_sents) >= 2 else lead_sents[0]
        think = (
            f"1. Xác định câu hỏi yêu cầu thông tin cơ bản về '{title}'.\n"
            f"2. Truy xuất dữ kiện mở đầu từ Wikipedia tiếng Việt: {lead_sents[0]}\n"
            f"3. Kiểm tra độ chính xác đối với '{title}' và bảo đảm diễn đạt hoàn toàn bằng tiếng Việt.\n"
            f"4. Tổng hợp thành câu trả lời rõ ràng, không suy diễn ngoài dữ kiện."
        )
        pairs.append({"question": q, "think": think, "answer": ans})
    else:
        q = f"Tóm tắt về {title} trong một câu."
        ans = lead_sents[0]
        think = (
            f"1. Yêu cầu: tóm tắt '{title}' chỉ trong một câu duy nhất.\n"
            f"2. Chọn câu định nghĩa đầy đủ và súc tích nhất: {lead_sents[0]}\n"
            f"3. Rà soát lại để không thêm câu thừa và chỉ dùng tiếng Việt."
        )
        pairs.append({"question": q, "think": think, "answer": ans})

    if len(all_sents) >= 4 and rng.random() < 0.75:
        start = rng.randint(2, len(all_sents) - 2)
        detail = " ".join(all_sents[start:start + 2])
        q = rng.choice([
            f"Hãy nêu một số thông tin chi tiết về {title}.",
            f"Có đặc điểm hoặc sự kiện đáng chú ý nào về {title}?",
        ])
        think = (
            f"1. Câu hỏi muốn biết chi tiết bổ sung về '{title}', không chỉ định nghĩa ban đầu.\n"
            f"2. Đối chiếu bối cảnh gốc: {lead_sents[0]}\n"
            f"3. Lựa chọn đoạn thông tin liên quan trực tiếp đến '{title}' và kiểm tra câu chữ tiếng Việt.\n"
            f"4. Trả lời mạch lạc."
        )
        pairs.append({"question": q, "think": think, "answer": detail})

    return pairs


# =========================================================
# 3. TẢI STREAMING, TRAIN TOKENIZER & ĐÓNG GÓI AN TOÀN
# =========================================================
def prepare_data(cfg: Config) -> Tokenizer:
    work = Path(cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    clean_path = work / "vi_wiki_clean.jsonl"
    tok_path = work / "tokenizer.json"
    train_bin = work / "train_tokens.bin"
    val_bin = work / "val_tokens.bin"
    sft_train_path = work / "train_sft.jsonl"
    sft_val_path = work / "val_sft.jsonl"
    ready_flag = work / ".data_ready"

    all_ready = ready_flag.exists() and all(
        p.exists() for p in [tok_path, train_bin, val_bin, sft_train_path, sft_val_path]
    )
    if all_ready and not cfg.rebuild_data:
        print("[Data] Dữ liệu Qusin VN đã sẵn sàng trong thư mục lưu, bỏ qua tải lại.")
        return Tokenizer.from_file(str(tok_path))

    if ready_flag.exists():
        ready_flag.unlink()

    print("[Data] Đang tải streaming từ wikimedia/wikipedia (20231101.vi)...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)

    kept, seen = 0, 0
    t0 = time.time()
    with open(clean_path, "w", encoding="utf-8") as fout:
        for row in ds:
            seen += 1
            cleaned = clean_vi_article(row.get("title", ""), row.get("text", ""))
            if not cleaned:
                continue
            fout.write(json.dumps({"title": row["title"], "text": cleaned}, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 2500 == 0:
                print(f"  -> Giữ {kept}/{cfg.max_articles} bài tiếng Việt (quét {seen} bài, {time.time() - t0:.1f}s)")
            if kept >= cfg.max_articles:
                break
    print(f"[Data] Hoàn tất lọc {kept} bài Wikipedia tiếng Việt.")

    print("[Tokenizer] Đang huấn luyện Byte-Level BPE tiếng Việt...")
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tok_limit = min(cfg.tok_articles, kept)

    def iter_tok_texts() -> Iterator[str]:
        with open(clean_path, "r", encoding="utf-8") as fin:
            for i, line in enumerate(fin):
                if i >= tok_limit:
                    break
                obj = json.loads(line)
                yield obj["title"] + "\n" + obj["text"]

    tokenizer.train_from_iterator(iter_tok_texts(), trainer=trainer)
    tokenizer.save(str(tok_path))
    print(f"[Tokenizer] Đã lưu {tok_path} (vocab thực tế: {tokenizer.get_vocab_size()})")

    print("[Data] Đang đóng gói tokens uint16 và dữ liệu SFT...")
    eos_id = tokenizer.token_to_id("<|eos|>")
    bos_id = tokenizer.token_to_id("<|bos|>")
    rng = random.Random(cfg.seed)

    tr_toks, va_toks, sft_tr_cnt, sft_va_cnt = 0, 0, 0, 0
    with (
        open(clean_path, "r", encoding="utf-8") as fin,
        open(train_bin, "wb") as f_tr_bin,
        open(val_bin, "wb") as f_va_bin,
        open(sft_train_path, "w", encoding="utf-8") as f_tr_sft,
        open(sft_val_path, "w", encoding="utf-8") as f_va_sft,
    ):
        for i, line in enumerate(fin):
            obj = json.loads(line)
            title, text = obj["title"], obj["text"]
            is_val = (i % cfg.val_mod == 0)

            ids = [bos_id] + tokenizer.encode(f"{title}\n{text}").ids + [eos_id]
            arr = np.asarray(ids, dtype=np.uint16)
            if is_val:
                f_va_bin.write(arr.tobytes())
                va_toks += len(ids)
            else:
                f_tr_bin.write(arr.tobytes())
                tr_toks += len(ids)

            if (sft_tr_cnt + sft_va_cnt) < cfg.max_sft_examples:
                for ex in build_sft_pairs(title, text, rng):
                    if (sft_tr_cnt + sft_va_cnt) >= cfg.max_sft_examples:
                        break
                    prompt = f"<|user|>\n{ex['question']}\n<|assistant|>\n"
                    resp = f"<think>\n{ex['think']}\n</think>\n{ex['answer']}"
                    p_ids = [bos_id] + tokenizer.encode(prompt).ids
                    r_ids = tokenizer.encode(resp).ids + [eos_id]
                    if len(p_ids) + len(r_ids) <= cfg.seq_len:
                        rec = json.dumps({"p_ids": p_ids, "r_ids": r_ids}, ensure_ascii=False) + "\n"
                        if is_val:
                            f_va_sft.write(rec)
                            sft_va_cnt += 1
                        else:
                            f_tr_sft.write(rec)
                            sft_tr_cnt += 1

    ready_flag.write_text(f"articles={kept}\n", encoding="utf-8")
    print(
        f"[Data] Pre-train tokens: train={tr_toks:,}, val={va_toks:,} | "
        f"SFT Wikipedia: train={sft_tr_cnt:,}, val={sft_va_cnt:,}"
    )
    return tokenizer


# =========================================================
# 4. KIẾN TRÚC QUSIN VN (RMSNorm + RoPE + SwiGLU)
# =========================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(norm + self.eps)).type_as(x) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=True,
        )
        return self.resid_drop(self.wo(y.transpose(1, 2).contiguous().view(B, T, C)))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class QusinVN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                targets[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return logits, loss


# =========================================================
# 5. BATCH SAMPLER, CHECKPOINT AN TOÀN & VÒNG HUẤN LUYỆN
# =========================================================
def get_pretrain_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device):
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Dữ liệu token quá ngắn ({len(data)} <= {seq_len + 1}). Hãy tăng --max_articles.")
    starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([data[s:s + seq_len].astype(np.int64) for s in starts])
    t = torch.from_numpy(x).to(device, non_blocking=True)
    return t, t


def load_sft_jsonl(path: Path, seq_len: int) -> List[Tuple[List[int], List[int]]]:
    items = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            obj = json.loads(line)
            if len(obj["p_ids"]) + len(obj["r_ids"]) <= seq_len:
                items.append((obj["p_ids"], obj["r_ids"]))
    return items


def build_identity_items(tokenizer: Tokenizer, seq_len: int) -> List[Tuple[List[int], List[int]]]:
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    items = []
    for q, think, ans in IDENTITY_QA:
        p_ids = [bos_id] + tokenizer.encode(f"<|user|>\n{q}\n<|assistant|>\n").ids
        r_ids = tokenizer.encode(f"<think>\n{think}\n</think>\n{ans}").ids + [eos_id]
        if len(p_ids) + len(r_ids) <= seq_len:
            items.append((p_ids, r_ids))
    return items


def get_sft_batch(
    items: List[Tuple[List[int], List[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
):
    batch = random.sample(items, k=min(batch_size, len(items)))
    max_len = max(len(p) + len(r) for p, r in batch)
    x = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    y = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (p_ids, r_ids) in enumerate(batch):
        full = p_ids + r_ids
        L = len(full)
        x[i, :L] = torch.tensor(full, dtype=torch.long)
        y[i, len(p_ids):L] = torch.tensor(r_ids, dtype=torch.long)
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    seen, decay, no_decay = set(), [], []
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def cosine_lr(step: int, total_steps: int, max_lr: float, warmup_ratio: float) -> float:
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def save_ckpt(path: Path, model: nn.Module, opt: torch.optim.Optimizer, step: int, stage: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "stage": stage},
        tmp,
    )
    os.replace(tmp, path)


def train_stage(
    stage_name: str,
    model: QusinVN,
    total_steps: int,
    max_lr: float,
    cfg: Config,
    ckpt_path: Path,
    get_train_batch,
    get_val_batch,
    device: torch.device,
) -> None:
    opt = make_optimizer(model, max_lr, cfg.weight_decay)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    start_step = 1
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if ckpt["step"] >= total_steps:
            print(f"[{stage_name}] Đã hoàn tất ({ckpt['step']}/{total_steps}), bỏ qua.")
            return
        opt.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"[{stage_name}] Tiếp tục từ step {start_step}/{total_steps}.")

    model.train()
    t0 = time.time()
    running_loss, log_steps = 0.0, 0

    for step in range(start_step, total_steps + 1):
        lr = cosine_lr(step - 1, total_steps, max_lr, cfg.warmup_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            xb, yb = get_train_batch()
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _, loss = model(xb, yb)
                    loss = loss / cfg.grad_accum
                scaler.scale(loss).backward()
            else:
                _, loss = model(xb, yb)
                loss = loss / cfg.grad_accum
                loss.backward()
            step_loss += loss.item()

        if use_amp:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        running_loss += step_loss
        log_steps += 1

        if step % 50 == 0 or step == total_steps:
            print(
                f"[{stage_name}] step {step:4d}/{total_steps} | "
                f"loss={running_loss / log_steps:.3f} | lr={lr:.2e} | {time.time() - t0:.1f}s"
            )
            running_loss, log_steps = 0.0, 0

        if (get_val_batch is not None) and (step % cfg.eval_every == 0 or step == total_steps):
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(10):
                    xv, yv = get_val_batch()
                    if use_amp:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                            _, vloss = model(xv, yv)
                    else:
                        _, vloss = model(xv, yv)
                    val_losses.append(vloss.item())
            print(f"  -> [{stage_name} VAL] val_loss={sum(val_losses) / len(val_losses):.3f}")
            model.train()

        if step % cfg.save_every == 0 or step == total_steps:
            save_ckpt(ckpt_path, model, opt, step, stage_name)
            print(f"  -> Đã lưu checkpoint: {ckpt_path}")


# =========================================================
# 6. HÀM HỎI ĐÁP QUSIN VN (HIỂN THỊ <think>...</think>)
# =========================================================
@torch.no_grad()
def ask_qusin_vn(
    model: QusinVN,
    tokenizer: Tokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 240,
    temperature: float = 0.4,
    top_k: int = 40,
    rep_penalty: float = 1.15,
) -> dict:
    model.eval()
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    think_start_id = tokenizer.token_to_id("<think>")
    think_end_id = tokenizer.token_to_id("</think>")
    skip_penalty = {eos_id, think_start_id, think_end_id}

    prompt = f"<|user|>\n{question.strip()}\n<|assistant|>\n"
    ids = [bos_id] + tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    prompt_len = len(ids)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.seq_len:]
        logits, _ = model(idx_cond)
        next_logits = logits[0, -1, :].float()

        if rep_penalty != 1.0:
            for tok in set(idx[0, prompt_len:].tolist()):
                if tok in skip_penalty:
                    continue
                val = next_logits[tok]
                next_logits[tok] = val / rep_penalty if val > 0 else val * rep_penalty

        if temperature <= 0.0:
            next_id = int(torch.argmax(next_logits).item())
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[-1]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        if next_id == eos_id:
            break
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)

    raw_text = tokenizer.decode(idx[0, prompt_len:].tolist(), skip_special_tokens=False)
    clean = lambda s: re.sub(r"<\|.*?\|>", "", s).strip()

    m = re.search(r"<think>(.*?)</think>(.*)", raw_text, flags=re.DOTALL)
    if m:
        return {"thinking": clean(m.group(1)), "answer": clean(m.group(2)), "raw": raw_text}
    if "<think>" in raw_text:
        return {
            "thinking": clean(raw_text.split("<think>", 1)[1]),
            "answer": "(Chưa kịp đóng thẻ </think> — hãy tăng --max_new_tokens)",
            "raw": raw_text,
        }
    return {"thinking": "", "answer": clean(raw_text), "raw": raw_text}


# =========================================================
# 7. CHẾ ĐỘ TRAIN & CHẾ ĐỘ CHAT
# =========================================================
def run_train(args) -> None:
    cfg = Config(
        work_dir=args.work_dir or default_work_dir(),
        max_articles=args.max_articles,
        pretrain_steps=args.pretrain_steps,
        sft_steps=args.sft_steps,
        rebuild_data=args.rebuild_data,
    )
    set_seed(cfg.seed)
    work = Path(cfg.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Qusin VN] Device: {device} | Lưu tại: {work}")

    tokenizer = prepare_data(cfg)
    cfg.vocab_size = tokenizer.get_vocab_size()
    (work / "config.json").write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model = QusinVN(cfg).to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Qusin VN] Số tham số: {n_params_m:.2f}M")

    # Stage 1: Pre-train Wikipedia tiếng Việt
    train_mm = np.memmap(work / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_mm = np.memmap(work / "val_tokens.bin", dtype=np.uint16, mode="r")
    train_val_fn = (
        (lambda: get_pretrain_batch(val_mm, cfg.batch_size, cfg.seq_len, device))
        if len(val_mm) > cfg.seq_len + 1
        else None
    )
    train_stage(
        stage_name="PRETRAIN_QUSIN_VN",
        model=model,
        total_steps=cfg.pretrain_steps,
        max_lr=cfg.pretrain_lr,
        cfg=cfg,
        ckpt_path=work / "ckpt_pretrain.pt",
        get_train_batch=lambda: get_pretrain_batch(train_mm, cfg.batch_size, cfg.seq_len, device),
        get_val_batch=train_val_fn,
        device=device,
    )

    # Stage 2: SFT suy luận + tự nhận diện Qusin VN (~1.5%)
    pad_id = tokenizer.token_to_id("<|pad|>")
    base_sft = load_sft_jsonl(work / "train_sft.jsonl", cfg.seq_len)
    sft_val = load_sft_jsonl(work / "val_sft.jsonl", cfg.seq_len)
    identity_items = build_identity_items(tokenizer, cfg.seq_len)
    repeat = max(1, min(60, int(len(base_sft) * cfg.identity_ratio / max(1, len(identity_items)))))
    sft_train = base_sft + identity_items * repeat
    print(
        f"[Qusin VN] SFT tổng: {len(sft_train):,} mẫu "
        f"(gồm {len(identity_items) * repeat} mẫu tự nhận diện x{repeat})."
    )
    sft_val_fn = (
        (lambda: get_sft_batch(sft_val, cfg.batch_size, pad_id, device))
        if len(sft_val) > 0
        else None
    )
    train_stage(
        stage_name="SFT_QUSIN_VN",
        model=model,
        total_steps=cfg.sft_steps,
        max_lr=cfg.sft_lr,
        cfg=cfg,
        ckpt_path=work / "ckpt_sft_qusin_vn.pt",
        get_train_batch=lambda: get_sft_batch(sft_train, cfg.batch_size, pad_id, device),
        get_val_batch=sft_val_fn,
        device=device,
    )

    # Lưu model cuối và nén bản gọn để tải về
    final_path = work / "model_qusin_vn_final.pt"
    tmp_final = final_path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), tmp_final)
    os.replace(tmp_final, final_path)

    (work / "model_info.json").write_text(
        json.dumps(
            {
                "model_name": "Qusin VN",
                "language": "vi",
                "data_source": "wikimedia/wikipedia (20231101.vi)",
                "params_millions": round(n_params_m, 2),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    model_zip = work / "qusin_vn_model.zip"
    with zipfile.ZipFile(model_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ["model_qusin_vn_final.pt", "tokenizer.json", "config.json", "model_info.json"]:
            fpath = work / fname
            if fpath.exists():
                zf.write(fpath, arcname=f"qusin_vn/{fname}")

    print(f"[Done] Đã lưu model: {final_path}")
    print(f"[Done] File zip gọn (~65 MB): {model_zip}")

    for q in ["Bạn là ai?", "Bạn sử dụng ngôn ngữ nào?", "Hà Nội là gì?"]:
        res = ask_qusin_vn(model, tokenizer, q, device, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
        print(f"\n=== Hỏi: {q} ===")
        print(f"[Suy nghĩ]:\n{res['thinking']}")
        print(f"[Trả lời]:\n{res['answer']}")


def run_chat(args) -> None:
    work = Path(args.work_dir or default_work_dir()).resolve()
    model_path = work / "model_qusin_vn_final.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Chưa thấy {model_path}. Hãy chạy chế độ --mode train trước."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config(**json.loads((work / "config.json").read_text(encoding="utf-8")))
    tokenizer = Tokenizer.from_file(str(work / "tokenizer.json"))
    model = QusinVN(cfg).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    print(f"[Qusin VN Chat] Sẵn sàng ({device}). Gõ 'thoat' để dừng.\n")
    while True:
        try:
            q = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in {"thoat", "exit", "quit"}:
            break
        res = ask_qusin_vn(
            model, tokenizer, q, device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"\n[Suy nghĩ]:\n{res['thinking']}")
        print(f"\n[Qusin VN]:\n{res['answer']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & chat Qusin VN (Wikipedia tiếng Việt)")
    parser.add_argument("--mode", choices=["train", "chat"], default="train")
    parser.add_argument("--work_dir", type=str, default="")
    parser.add_argument("--max_articles", type=int, default=20000)
    parser.add_argument("--pretrain_steps", type=int, default=2000)
    parser.add_argument("--sft_steps", type=int, default=800)
    parser.add_argument("--max_new_tokens", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--rebuild_data", action="store_true")
    args = parser.parse_args()

    if args.mode == "chat":
        run_chat(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
