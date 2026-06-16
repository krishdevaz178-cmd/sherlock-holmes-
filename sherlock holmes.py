import math
import time
import warnings
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter
import urllib.request

warnings.filterwarnings("ignore")
torch.backends.cuda.matmul.allow_tf32 = True   # ✅ faster matmul on A100/T4
torch.backends.cudnn.allow_tf32       = True   # ✅ faster convolutions
torch.backends.cudnn.benchmark        = True   # ✅ auto-tune for best speed

# ─────────────────────────────────────────────────────────────
# 1. DOWNLOAD ALL SHERLOCK HOLMES BOOKS
# ─────────────────────────────────────────────────────────────
books = {
    "Adventures of Sherlock Holmes": "https://www.gutenberg.org/files/1661/1661-0.txt",
    "Memoirs of Sherlock Holmes":    "https://www.gutenberg.org/files/834/834-0.txt",
    "Return of Sherlock Holmes":     "https://www.gutenberg.org/files/108/108-0.txt",
    "Hound of the Baskervilles":     "https://www.gutenberg.org/files/2852/2852-0.txt",
    "A Study in Scarlet":            "https://www.gutenberg.org/files/244/244-0.txt",
    "The Sign of the Four":          "https://www.gutenberg.org/files/2097/2097-0.txt",
    "His Last Bow":                  "https://www.gutenberg.org/files/2350/2350-0.txt",
    "The Valley of Fear":            "https://www.gutenberg.org/files/3289/3289-0.txt",
}

raw = ""
for name, url in books.items():
    try:
        print(f"Downloading: {name}...")
        urllib.request.urlretrieve(url, "tmp.txt")
        with open("tmp.txt", "r", encoding="utf-8") as f:
            text = f.read()
        for marker in ["*** START OF", "*** START OF THE PROJECT"]:
            idx = text.find(marker)
            if idx != -1:
                text = text[text.find("\n", idx)+1:]
        for marker in ["*** END OF", "End of the Project Gutenberg"]:
            idx = text.find(marker)
            if idx != -1:
                text = text[:idx]
        raw += text + " "
        print(f"  ✅ Done ({len(text.split()):,} words)")
    except Exception as e:
        print(f"  ❌ Failed: {e}")

print(f"\nTotal words: {len(raw.split()):,}")

raw = raw.lower()
raw = re.sub(r"[^a-z\s']", " ", raw)
raw = re.sub(r"\s+", " ", raw).strip()
all_words = raw.split()
print(f"Clean words: {len(all_words):,}")

# ─────────────────────────────────────────────────────────────
# 2. VOCABULARY
# ─────────────────────────────────────────────────────────────
word_counts = Counter(all_words)
MAX_VOCAB   = 10000
most_common = [w for w, _ in word_counts.most_common(MAX_VOCAB)]
vocab       = ["<unk>", "<pad>", "<eos>"] + most_common
word_to_ix  = {w: i for i, w in enumerate(vocab)}
ix_to_word  = {i: w for w, i in word_to_ix.items()}

UNK        = word_to_ix["<unk>"]
PAD        = word_to_ix["<pad>"]
EOS        = word_to_ix["<eos>"]
vocab_size = len(vocab)

def encode(word):
    return word_to_ix.get(word, UNK)

# ─────────────────────────────────────────────────────────────
# 3. HYPER-PARAMETERS
# ─────────────────────────────────────────────────────────────
CONTEXT_SIZE = 32     # longer context!
EMBED_SIZE   = 384
N_HEADS      = 8
FFN_DIM      = 1024
N_LAYERS     = 6
EPOCHS       = 40
LR           = 0.001
BATCH_SIZE   = 512
DROPOUT      = 0.1
GRAD_CLIP    = 1.0

# ─────────────────────────────────────────────────────────────
# 4. DATASET — ✅ REAL GPT STYLE (predicts every token!)
# ─────────────────────────────────────────────────────────────
tokens = [encode(w) for w in all_words]

# ✅ GPT style: input = tokens[i:i+CTX], target = tokens[i+1:i+CTX+1]
# This gives 32x more learning signals per sample!
x_list, y_list = [], []
for i in range(0, len(tokens) - CONTEXT_SIZE - 1, CONTEXT_SIZE // 2):  # 50% overlap
    x_list.append(tokens[i          : i + CONTEXT_SIZE    ])
    y_list.append(tokens[i + 1      : i + CONTEXT_SIZE + 1])  # shifted by 1!

# ✅ Use tensors directly — faster than list of lists
X = torch.tensor(x_list, dtype=torch.long)
Y = torch.tensor(y_list, dtype=torch.long)

print(f"\nVocab size       : {vocab_size:,}")
print(f"Training samples : {len(x_list):,}")

# ✅ persistent_workers + prefetch for max speed
loader = DataLoader(
    TensorDataset(X, Y),
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
    num_workers=0,
    drop_last=True,   # ✅ avoids uneven batches
)

print(f"Batches / epoch  : {len(loader):,}")

# ─────────────────────────────────────────────────────────────
# 5. POSITIONAL ENCODING
# ─────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

# ─────────────────────────────────────────────────────────────
# 6. MODEL — ✅ outputs ALL positions (real GPT style)
# ─────────────────────────────────────────────────────────────
class OmniX(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, EMBED_SIZE, padding_idx=PAD)
        self.pos   = PositionalEncoding(EMBED_SIZE, dropout=DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=EMBED_SIZE,
            nhead=N_HEADS,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.ln  = nn.LayerNorm(EMBED_SIZE)
        self.fc  = nn.Linear(EMBED_SIZE, vocab_size, bias=False)
        self.fc.weight = self.embed.weight   # weight tying
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embed.weight, std=0.02)
        self.embed.weight.data[PAD].zero_()

    def forward(self, x):
        mask = nn.Transformer.generate_square_subsequent_mask(
            x.size(1), device=x.device
        )
        emb = self.pos(self.embed(x) * math.sqrt(EMBED_SIZE))
        out = self.transformer(emb, mask=mask, is_causal=True)
        out = self.ln(out)          # ✅ ALL positions not just last!
        return self.fc(out)         # [batch, seq, vocab]

# ─────────────────────────────────────────────────────────────
# 7. SETUP
# ─────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = OmniX().to(device)

# ✅ compile model for extra speed (PyTorch 2.0+)
try:
    model = torch.compile(model)
    print("✅ torch.compile() enabled — extra speed!")
except:
    print("torch.compile() not available, continuing normally")

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model parameters : {total_params:,}")
print(f"Training on      : {device}")

# ✅ loss over ALL positions now
loss_fn   = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-2,
    betas=(0.9, 0.95),
    fused=True,         # ✅ fused optimizer = faster on CUDA
)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=LR,
    epochs=EPOCHS,
    steps_per_epoch=len(loader),
    pct_start=0.05,
    anneal_strategy='cos',
)

# ─────────────────────────────────────────────────────────────
# 8. TRAINING — ✅ with mixed precision for max speed!
# ─────────────────────────────────────────────────────────────
print(f"\nTraining for {EPOCHS} epochs...\n")

scaler   = torch.cuda.amp.GradScaler()   # ✅ mixed precision scaler
best_loss = float('inf')
model.train()

for epoch in range(EPOCHS):
    total_loss = 0.0
    total_toks = 0
    t0 = time.time()

    for bx, by in loader:
        bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        # ✅ Mixed precision forward pass (float16 = 2x faster on GPU!)
        with torch.cuda.amp.autocast():
            logits = model(bx)                          # [B, S, V]
            loss   = loss_fn(
                logits.view(-1, vocab_size),            # [B*S, V]
                by.view(-1)                             # [B*S]
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * bx.numel()
        total_toks += bx.numel()

    avg_loss = total_loss / total_toks
    ppl      = math.exp(min(avg_loss, 20))   # perplexity

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save({
            "model_state": model.state_dict(),
            "word_to_ix":  word_to_ix,
            "ix_to_word":  ix_to_word,
            "config": {
                "vocab_size":   vocab_size,
                "embed_size":   EMBED_SIZE,
                "n_heads":      N_HEADS,
                "ffn_dim":      FFN_DIM,
                "n_layers":     N_LAYERS,
                "context_size": CONTEXT_SIZE,
            }
        }, "/kaggle/working/omnix_best.pt")

    if epoch % 5 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
              f"PPL: {ppl:.1f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f} | "
              f"Time: {time.time()-t0:.1f}s")

print(f"\nTraining complete! Best loss: {best_loss:.4f}")
print("Model saved to /kaggle/working/omnix_best.pt ✅")

# ─────────────────────────────────────────────────────────────
# 9. GENERATION — top-k + top-p + repetition penalty
# ─────────────────────────────────────────────────────────────
def generate(prompt,
             length=80,
             temperature=0.8,
             top_k=50,
             top_p=0.92,
             repetition_penalty=1.3):

    model.eval()
    words   = prompt.lower().split()
    tok_ids = [encode(w) for w in words]

    if len(tok_ids) < CONTEXT_SIZE:
        tok_ids = [tok_ids[0]] * (CONTEXT_SIZE - len(tok_ids)) + tok_ids

    generated = list(prompt.lower().split())

    with torch.no_grad():
        for _ in range(length):
            ctx    = tok_ids[-CONTEXT_SIZE:]
            x      = torch.tensor([ctx], dtype=torch.long, device=device)

            with torch.cuda.amp.autocast():
                logits = model(x)[0, -1, :]   # ✅ take last position only

            # repetition penalty
            for prev_id in set(tok_ids[-20:]):
                if logits[prev_id] > 0:
                    logits[prev_id] /= repetition_penalty
                else:
                    logits[prev_id] *= repetition_penalty

            logits = logits / temperature

            # top-k
            top_k_logits, top_k_idx = torch.topk(logits, top_k)

            # top-p nucleus
            probs      = torch.softmax(top_k_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            nucleus    = cumulative - probs < top_p
            probs[~nucleus] = 0
            probs      = probs / probs.sum()

            chosen    = torch.multinomial(probs, 1).item()
            next_id   = top_k_idx[chosen].item()
            next_word = ix_to_word[next_id]

            if next_word in ["<pad>", "<unk>", "<eos>"]:
                continue

            generated.append(next_word)
            tok_ids.append(next_id)

    return " ".join(generated)

# ─────────────────────────────────────────────────────────────
# 10. TEST
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("OMNIX FINAL — GENERATION TEST")
print("=" * 60)

prompts = [
    "sherlock holmes",
    "my dear watson",
    "the inspector said",
    "it was a dark",
    "i have no doubt",
    "holmes picked up",
    "elementary my dear",
    "mr sherlock holmes laughed",
    "it is a capital",
    "you see but you",
]

for prompt in prompts:
    print(f"\nPrompt : '{prompt}'")
    print(f"► {generate(prompt, length=60, temperature=0.8)}")
