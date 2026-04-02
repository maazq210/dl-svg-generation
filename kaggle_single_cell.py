# ============================================================================
# DL Spring 2026 - SVG Generation Kaggle Competition
# Hybrid: Character-Level GPT Transformer + TF-IDF Retrieval Fallback
# Copy this entire file into a SINGLE Kaggle notebook code cell and run.
# Make sure GPU is enabled: Settings > Accelerator > GPU T4 x2
# Make sure Internet is OFF (competition requirement)
# ============================================================================

import pandas as pd
import numpy as np
import re
import csv
import os
import time
import math
import xml.etree.ElementTree as ET

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import warnings
warnings.filterwarnings('ignore')

# ── Config ──
SEED = 42
MAX_PROMPT_CHARS = 200
MAX_SVG_CHARS = 1024
EMBED_DIM = 256
N_HEADS = 8
N_LAYERS = 6
DROPOUT = 0.1
BATCH_SIZE = 16
EPOCHS = 5
LR = 3e-4
TEMPERATURE = 0.8
TOP_K = 50

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
if device.type == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')

# ── Paths ──
DATA_DIR = None
if os.path.exists('/kaggle/input'):
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'train.csv' in files:
            DATA_DIR = root
            break
if DATA_DIR is None:
    DATA_DIR = './dl-spring-2026-svg-generation'
print(f'Data directory: {DATA_DIR}')

# ── Load data ──
train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
print(f'Train: {len(train)} rows, Test: {len(test)} rows')

train['svg_len'] = train['svg'].str.len()
print(f'SVG length distribution:')
print(train['svg_len'].describe())
for t in [512, 1024, 2048, 4096]:
    n = (train['svg_len'] <= t).sum()
    print(f'  <= {t} chars: {n} ({100*n/len(train):.1f}%)')

train_filtered = train[train['svg_len'] <= MAX_SVG_CHARS].copy().reset_index(drop=True)
print(f'\nUsing {len(train_filtered)} training examples with SVG <= {MAX_SVG_CHARS} chars')


# ============================================================================
# TOKENIZER & DATASET
# ============================================================================

class CharTokenizer:
    PAD, BOS, EOS, SEP = 0, 1, 2, 3
    def __init__(self):
        self.char2idx = {'<PAD>': 0, '<BOS>': 1, '<EOS>': 2, '<SEP>': 3}
        self.idx2char = {0: '', 1: '', 2: '', 3: ''}
        self._next = 4
    def build_vocab(self, texts):
        chars = set()
        for t in texts:
            chars.update(t)
        for c in sorted(chars):
            if c not in self.char2idx:
                self.char2idx[c] = self._next
                self.idx2char[self._next] = c
                self._next += 1
        print(f'Vocab size: {self.vocab_size} ({self._next - 4} unique chars + 4 special)')
    @property
    def vocab_size(self):
        return self._next
    def encode(self, text):
        return [self.char2idx.get(c, self.PAD) for c in text]
    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.EOS: break
            if i in (self.PAD, self.BOS, self.SEP): continue
            out.append(self.idx2char.get(i, ''))
        return ''.join(out)


class SVGDataset(Dataset):
    def __init__(self, prompts, svgs, tok, max_prompt, max_svg):
        self.prompts = prompts
        self.svgs = svgs
        self.tok = tok
        self.max_prompt = max_prompt
        self.max_svg = max_svg
        self.seq_len = max_prompt + max_svg + 3
    def __len__(self):
        return len(self.prompts)
    def __getitem__(self, idx):
        p_ids = self.tok.encode(self.prompts[idx][:self.max_prompt])
        s_ids = self.tok.encode(self.svgs[idx][:self.max_svg])
        seq = [self.tok.BOS] + p_ids + [self.tok.SEP] + s_ids + [self.tok.EOS]
        if len(seq) < self.seq_len:
            seq += [self.tok.PAD] * (self.seq_len - len(seq))
        else:
            seq = seq[:self.seq_len]
            seq[-1] = self.tok.EOS
        inp = torch.tensor(seq[:-1], dtype=torch.long)
        tgt = torch.tensor(seq[1:], dtype=torch.long)
        sep_pos = len(p_ids) + 1
        mask = torch.zeros(len(tgt), dtype=torch.float)
        mask[sep_pos:] = 1.0
        mask[tgt == self.tok.PAD] = 0.0
        return inp, tgt, mask


tokenizer = CharTokenizer()
all_texts = train_filtered['prompt'].tolist() + train_filtered['svg'].tolist() + test['prompt'].tolist()
tokenizer.build_vocab(all_texts)

dataset = SVGDataset(
    train_filtered['prompt'].tolist(), train_filtered['svg'].tolist(),
    tokenizer, MAX_PROMPT_CHARS, MAX_SVG_CHARS
)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
print(f'Dataset: {len(dataset)} examples, Seq length: {dataset.seq_len}')


# ============================================================================
# MODEL
# ============================================================================

class SVGGeneratorGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, n_heads=8, n_layers=6,
                 max_seq_len=1227, dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)
        self.apply(self._init_w)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    @staticmethod
    def _init_w(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.drop(self.tok_emb(x) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        pad_mask = (x == 0)
        h = self.blocks(h, mask=causal, src_key_padding_mask=pad_mask)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def generate(self, prefix_ids, tokenizer, max_new=1024, temperature=0.8, top_k=50):
        self.eval()
        ids = prefix_ids.clone()
        for _ in range(max_new):
            if ids.shape[1] >= self.max_seq_len: break
            logits = self(ids)[:, -1, :] / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if nxt.item() == tokenizer.EOS: break
        return ids


model = SVGGeneratorGPT(
    vocab_size=tokenizer.vocab_size, embed_dim=EMBED_DIM, n_heads=N_HEADS,
    n_layers=N_LAYERS, max_seq_len=dataset.seq_len, dropout=DROPOUT
).to(device)
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters')


# ============================================================================
# TRAINING
# ============================================================================

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(dataloader) * EPOCHS
warmup_steps = min(500, total_steps // 10)

def lr_lambda(step):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
best_loss = float('inf')
step = 0

for epoch in range(EPOCHS):
    model.train()
    epoch_loss, n_batches = 0.0, 0
    t0 = time.time()
    for inp, tgt, mask in dataloader:
        inp, tgt, mask = inp.to(device), tgt.to(device), mask.to(device)
        logits = model(inp)
        loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), tgt.reshape(-1), reduction='none')
        loss = (loss * mask.reshape(-1)).sum() / mask.sum().clamp(min=1)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1
        epoch_loss += loss.item()
        n_batches += 1
        if step % 300 == 0:
            print(f'  step {step}: loss={loss.item():.4f}  lr={scheduler.get_last_lr()[0]:.6f}')
    avg = epoch_loss / n_batches
    print(f'Epoch {epoch+1}/{EPOCHS}  avg_loss={avg:.4f}  time={time.time()-t0:.0f}s')
    if avg < best_loss:
        best_loss = avg
        torch.save(model.state_dict(), 'best_model.pth')

print(f'\nBest loss: {best_loss:.4f}')
model.load_state_dict(torch.load('best_model.pth', map_location=device))
print('Loaded best checkpoint.')


# ============================================================================
# SVG POST-PROCESSING & GENERATION
# ============================================================================

def sanitize_xml(svg_str):
    svg_str = re.sub(r'<\?xml[^?]*\?>', '', svg_str).strip()
    svg_str = re.sub(r'<!DOCTYPE[^>]*>', '', svg_str).strip()
    svg_str = re.sub(r'<!--.*?-->', '', svg_str, flags=re.DOTALL)
    svg_str = re.sub(r'fill="\s+fill-opacity', 'fill="none" fill-opacity', svg_str)
    svg_str = re.sub(r'(\w+)="\s+(\w+[-\w]*)=', r'\1="none" \2=', svg_str)
    svg_str = re.sub(r'\s+filling="[^"]*"', '', svg_str)
    svg_str = re.sub(r'&(?!amp;|lt;|gt;|quot;|apos;|#x?[0-9a-fA-F]+;)', '&amp;', svg_str)
    svg_str = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', svg_str)
    return svg_str

def fix_svg_wrapper(svg_str):
    svg_str = str(svg_str).strip().replace('""', '"')
    svg_str = sanitize_xml(svg_str)
    if 'xmlns=' not in svg_str:
        svg_str = svg_str.replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    svg_str = re.sub(r'width="[^"]*"', 'width="256"', svg_str, count=1)
    svg_str = re.sub(r'height="[^"]*"', 'height="256"', svg_str, count=1)
    return svg_str

def validate_xml(svg_str):
    try:
        ET.fromstring(svg_str)
        return True
    except ET.ParseError:
        return False

def make_fallback_svg():
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" '
            'viewBox="0 0 256 256"><rect x="0" y="0" width="256" height="256" fill="white"/>'
            '<circle cx="128" cy="128" r="64" fill="gray"/></svg>')

def process_svg(svg_str):
    try:
        svg_str = fix_svg_wrapper(svg_str)
        paths = list(re.finditer(r'<path[^/]*/>', svg_str))
        if len(paths) > 256:
            for m in reversed(paths[256:]):
                svg_str = svg_str[:m.start()] + svg_str[m.end():]
        if len(svg_str) > 16000:
            paths = list(re.finditer(r'<path[^/]*/>', svg_str))
            while len(svg_str) > 16000 and paths:
                m = paths.pop()
                svg_str = svg_str[:m.start()] + svg_str[m.end():]
        if len(svg_str) > 16000 or '<svg' not in svg_str:
            return make_fallback_svg()
        if not validate_xml(svg_str):
            return make_fallback_svg()
        return svg_str
    except Exception:
        return make_fallback_svg()

def generate_svg(model, prompt, tokenizer, device, max_new=1024, temperature=0.8, top_k=50):
    model.eval()
    prefix = [tokenizer.BOS] + tokenizer.encode(prompt[:MAX_PROMPT_CHARS]) + [tokenizer.SEP]
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    out = model.generate(ids, tokenizer, max_new=max_new, temperature=temperature, top_k=top_k)
    all_ids = out[0].cpu().tolist()
    sep_idx = all_ids.index(tokenizer.SEP) if tokenizer.SEP in all_ids else 0
    return tokenizer.decode(all_ids[sep_idx + 1:])

# Quick test
print('Testing generation...')
test_svg = generate_svg(model, test.iloc[0]['prompt'], tokenizer, device)
print(f'Generated length: {len(test_svg)}, Valid XML: {validate_xml(test_svg) if "<svg" in test_svg else False}')
print(f'First 200 chars: {test_svg[:200]}')


# ============================================================================
# TF-IDF RETRIEVAL FALLBACK
# ============================================================================

print('\nBuilding TF-IDF retrieval index...')

def preprocess_prompt(text):
    return re.sub(r'\s+', ' ', str(text).lower().strip())

train_prompts = train['prompt'].apply(preprocess_prompt).tolist()
test_prompts = test['prompt'].apply(preprocess_prompt).tolist()

vectorizer = TfidfVectorizer(
    max_features=80000, ngram_range=(1, 3),
    stop_words='english', sublinear_tf=True, min_df=2, dtype=np.float32
)
vectorizer.fit(train_prompts + test_prompts)
train_tfidf = vectorizer.transform(train_prompts)
test_tfidf = vectorizer.transform(test_prompts)

best_indices, best_scores = [], []
for i in range(0, len(test_prompts), 50):
    sims = cosine_similarity(test_tfidf[i:i+50], train_tfidf)
    best_indices.extend(sims.argmax(axis=1).tolist())
    best_scores.extend(sims.max(axis=1).tolist())
best_scores = np.array(best_scores)
print(f'TF-IDF ready. Sim stats: min={best_scores.min():.3f}, mean={best_scores.mean():.3f}, max={best_scores.max():.3f}')

def get_retrieval_svg(test_idx):
    return process_svg(train.iloc[best_indices[test_idx]]['svg'])


# ============================================================================
# HYBRID SUBMISSION
# ============================================================================

print('\nGenerating SVGs for test set...')
submission_rows = []
stats = {'model': 0, 'retrieval': 0, 'fallback': 0}
t0 = time.time()

for i in range(len(test)):
    test_id = test.iloc[i]['id']
    prompt = test.iloc[i]['prompt']
    svg = None

    # Try model generation
    try:
        raw = generate_svg(model, prompt, tokenizer, device, max_new=MAX_SVG_CHARS, temperature=TEMPERATURE, top_k=TOP_K)
        processed = process_svg(raw)
        if processed != make_fallback_svg() and validate_xml(processed):
            svg = processed
            stats['model'] += 1
    except Exception:
        pass

    # Fallback to TF-IDF
    if svg is None:
        retrieval = get_retrieval_svg(i)
        if retrieval != make_fallback_svg():
            svg = retrieval
            stats['retrieval'] += 1
        else:
            svg = make_fallback_svg()
            stats['fallback'] += 1

    submission_rows.append({'id': test_id, 'svg': svg})

    if (i + 1) % 100 == 0:
        elapsed = time.time() - t0
        print(f'  {i+1}/{len(test)} ({elapsed:.0f}s) model={stats["model"]} retrieval={stats["retrieval"]} fallback={stats["fallback"]}')

print(f'\nDone in {time.time()-t0:.0f}s')
print(f'Model: {stats["model"]} ({100*stats["model"]/len(test):.1f}%)')
print(f'Retrieval: {stats["retrieval"]} ({100*stats["retrieval"]/len(test):.1f}%)')
print(f'Fallback: {stats["fallback"]} ({100*stats["fallback"]/len(test):.1f}%)')


# ============================================================================
# SAVE & VERIFY
# ============================================================================

sub_df = pd.DataFrame(submission_rows)
output_path = 'submission.csv'
sub_df.to_csv(output_path, index=False, quoting=csv.QUOTE_NONNUMERIC)
print(f'\nSaved to {output_path} ({os.path.getsize(output_path)/1024:.1f} KB)')

verify = pd.read_csv(output_path)
print(f'Rows: {len(verify)}')
print(f'All IDs match: {(verify["id"] == test["id"]).all()}')
print(f'All start with <svg: {verify["svg"].str.startswith("<svg").all()}')
print(f'Max SVG len: {verify["svg"].str.len().max()}')
invalid = sum(1 for _, r in verify.iterrows() if not validate_xml(r['svg']))
print(f'Invalid XML: {invalid} / {len(verify)}')
print('\nDONE! submission.csv is ready.')
