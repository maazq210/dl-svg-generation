# ============================================================================
# DL Spring 2026 - SVG Generation Kaggle Competition
# CPU-Only: Enhanced TF-IDF Retrieval + Color Adaptation + Top-K Re-ranking
# Copy this entire file into a SINGLE Kaggle notebook code cell and run.
# No GPU needed. Internet OFF.
# ============================================================================

import pandas as pd
import numpy as np
import re
import csv
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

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


# ============================================================================
# COLOR EXTRACTION & ADAPTATION
# ============================================================================

# Map of color words to hex values for SVG rewriting
COLOR_MAP = {
    'red': '#FF0000', 'dark red': '#8B0000', 'light red': '#FF6666',
    'blue': '#0000FF', 'dark blue': '#00008B', 'light blue': '#ADD8E6', 'navy': '#000080',
    'green': '#008000', 'dark green': '#006400', 'light green': '#90EE90', 'lime': '#00FF00',
    'yellow': '#FFFF00', 'gold': '#FFD700', 'orange': '#FFA500',
    'purple': '#800080', 'violet': '#EE82EE', 'magenta': '#FF00FF', 'pink': '#FFC0CB',
    'brown': '#8B4513', 'tan': '#D2B48C', 'beige': '#F5F5DC',
    'black': '#000000', 'white': '#FFFFFF', 'gray': '#808080', 'grey': '#808080',
    'silver': '#C0C0C0', 'cyan': '#00FFFF', 'teal': '#008080',
    'maroon': '#800000', 'olive': '#808000', 'coral': '#FF7F50',
    'salmon': '#FA8072', 'turquoise': '#40E0D0', 'indigo': '#4B0082',
    'crimson': '#DC143C', 'scarlet': '#FF2400', 'aqua': '#00FFFF',
    'lavender': '#E6E6FA', 'ivory': '#FFFFF0', 'khaki': '#F0E68C',
}

# Also accept CSS color names directly
CSS_COLORS = {
    'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown',
    'black', 'white', 'gray', 'grey', 'cyan', 'teal', 'magenta', 'lime',
    'navy', 'maroon', 'olive', 'silver', 'gold', 'coral', 'salmon',
    'turquoise', 'indigo', 'violet', 'crimson', 'aqua', 'lavender', 'ivory', 'khaki',
    'beige', 'tan',
}


def extract_colors_from_prompt(prompt):
    """Extract color words from a text prompt, ordered by appearance."""
    prompt_lower = prompt.lower()
    colors = []
    # Check multi-word colors first (e.g., "dark blue")
    for color_name in sorted(COLOR_MAP.keys(), key=len, reverse=True):
        if color_name in prompt_lower:
            colors.append((prompt_lower.index(color_name), color_name, COLOR_MAP[color_name]))
    # Sort by position in prompt (first mentioned = most important)
    colors.sort(key=lambda x: x[0])
    # Deduplicate
    seen = set()
    unique = []
    for pos, name, hex_val in colors:
        if name not in seen:
            seen.add(name)
            unique.append((name, hex_val))
    return unique


def extract_colors_from_svg(svg_str):
    """Extract fill and stroke colors from SVG."""
    fills = re.findall(r'fill="([^"]+)"', svg_str)
    strokes = re.findall(r'stroke="([^"]+)"', svg_str)
    # Filter out 'none', 'transparent', urls
    colors = []
    for c in fills + strokes:
        c = c.strip().lower()
        if c not in ('none', 'transparent', '') and not c.startswith('url'):
            colors.append(c)
    return colors


def adapt_colors(svg_str, prompt):
    """Rewrite prominent SVG colors to match colors mentioned in the prompt."""
    prompt_colors = extract_colors_from_prompt(prompt)
    if not prompt_colors:
        return svg_str  # No color info in prompt, keep as-is

    svg_colors = extract_colors_from_svg(svg_str)
    if not svg_colors:
        return svg_str

    # Count SVG colors by frequency (most frequent = background/dominant)
    color_counts = Counter(svg_colors)
    sorted_svg_colors = [c for c, _ in color_counts.most_common()]

    # Skip white/black backgrounds — they're usually correct
    fg_colors = [c for c in sorted_svg_colors if c not in ('#ffffff', '#fff', 'white', '#000000', '#000', 'black')]
    if not fg_colors:
        fg_colors = sorted_svg_colors

    # Build replacement map: map top SVG foreground colors to prompt colors
    replacements = {}
    for i, (color_name, hex_val) in enumerate(prompt_colors):
        if i < len(fg_colors):
            old_color = fg_colors[i]
            if old_color != hex_val.lower() and old_color != color_name:
                replacements[old_color] = hex_val

    # Apply replacements
    for old, new in replacements.items():
        # Replace in fill="..." and stroke="..."
        svg_str = svg_str.replace(f'fill="{old}"', f'fill="{new}"')
        svg_str = svg_str.replace(f'stroke="{old}"', f'stroke="{new}"')
        # Also handle case variations
        svg_str = svg_str.replace(f'fill="{old.upper()}"', f'fill="{new}"')
        svg_str = svg_str.replace(f'stroke="{old.upper()}"', f'stroke="{new}"')

    return svg_str


# ============================================================================
# SVG POST-PROCESSING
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


# ============================================================================
# ENHANCED TF-IDF RETRIEVAL WITH TOP-K RE-RANKING
# ============================================================================

print('Building TF-IDF retrieval index...')
t0 = time.time()

def preprocess_prompt(text):
    return re.sub(r'\s+', ' ', str(text).lower().strip())

train_prompts_raw = train['prompt'].tolist()
train_prompts = [preprocess_prompt(p) for p in train_prompts_raw]
test_prompts_raw = test['prompt'].tolist()
test_prompts = [preprocess_prompt(p) for p in test_prompts_raw]

# Primary TF-IDF: trigram word features
vectorizer_word = TfidfVectorizer(
    max_features=80000, ngram_range=(1, 3),
    stop_words='english', sublinear_tf=True, min_df=2, dtype=np.float32
)
vectorizer_word.fit(train_prompts + test_prompts)
train_tfidf_w = vectorizer_word.transform(train_prompts)
test_tfidf_w = vectorizer_word.transform(test_prompts)

# Secondary TF-IDF: character n-grams (catches typos, partial matches)
vectorizer_char = TfidfVectorizer(
    max_features=50000, analyzer='char_wb', ngram_range=(3, 5),
    sublinear_tf=True, min_df=2, dtype=np.float32
)
vectorizer_char.fit(train_prompts + test_prompts)
train_tfidf_c = vectorizer_char.transform(train_prompts)
test_tfidf_c = vectorizer_char.transform(test_prompts)

print(f'TF-IDF built in {time.time()-t0:.1f}s')
print(f'Word features: {train_tfidf_w.shape[1]}, Char features: {train_tfidf_c.shape[1]}')

# ── Precompute SVG metadata for re-ranking ──
print('Precomputing SVG metadata...')
train_svg_lens = train['svg'].str.len().values
train_svg_valid = np.array([validate_xml(fix_svg_wrapper(s)) for s in train['svg'].values])
print(f'Valid training SVGs: {train_svg_valid.sum()} / {len(train)}')


def get_top_k_candidates(test_idx, k=5):
    """Get top-K candidates using combined word + char TF-IDF."""
    # Word similarity
    sims_w = cosine_similarity(test_tfidf_w[test_idx:test_idx+1], train_tfidf_w).flatten()
    # Char similarity
    sims_c = cosine_similarity(test_tfidf_c[test_idx:test_idx+1], train_tfidf_c).flatten()
    # Combined score (word-heavy, char as tiebreaker)
    combined = 0.7 * sims_w + 0.3 * sims_c

    # Get top-K indices
    top_k_idx = np.argsort(combined)[-k:][::-1]
    top_k_scores = combined[top_k_idx]
    return list(zip(top_k_idx.tolist(), top_k_scores.tolist()))


def select_best_candidate(candidates, prompt):
    """Re-rank candidates based on validity, compactness, and color match."""
    prompt_colors = extract_colors_from_prompt(prompt)
    prompt_color_names = {name for name, _ in prompt_colors}

    best_svg = None
    best_score = -1

    for train_idx, sim_score in candidates:
        svg_raw = train.iloc[train_idx]['svg']
        svg = process_svg(svg_raw)

        if svg == make_fallback_svg():
            continue

        # Base score from TF-IDF similarity
        score = sim_score

        # Bonus for valid XML (already guaranteed by process_svg, but just in case)
        if validate_xml(svg):
            score += 0.05

        # Bonus for reasonable SVG length (not too short, not too long)
        svg_len = len(svg)
        if 100 < svg_len < 8000:
            score += 0.02

        # Bonus for color match between prompt and SVG
        if prompt_color_names:
            svg_colors = extract_colors_from_svg(svg)
            svg_color_text = ' '.join(svg_colors).lower()
            color_matches = sum(1 for cn in prompt_color_names if cn in svg_color_text)
            score += 0.03 * color_matches

        if score > best_score:
            best_score = score
            best_svg = svg

    return best_svg


# ============================================================================
# GENERATE SUBMISSION
# ============================================================================

print('\nGenerating SVGs for test set...')
submission_rows = []
stats = {'adapted': 0, 'retrieval': 0, 'fallback': 0}
t0 = time.time()

for i in range(len(test)):
    test_id = test.iloc[i]['id']
    prompt = test.iloc[i]['prompt']
    svg = None

    # Get top-K candidates
    candidates = get_top_k_candidates(i, k=5)

    # Select best candidate via re-ranking
    svg = select_best_candidate(candidates, prompt)

    if svg is not None:
        # Try color adaptation
        adapted = adapt_colors(svg, prompt)
        if validate_xml(adapted):
            svg = adapted
            stats['adapted'] += 1
        else:
            stats['retrieval'] += 1
    else:
        svg = make_fallback_svg()
        stats['fallback'] += 1

    submission_rows.append({'id': test_id, 'svg': svg})

    if (i + 1) % 100 == 0:
        elapsed = time.time() - t0
        print(f'  {i+1}/{len(test)} ({elapsed:.0f}s) '
              f'adapted={stats["adapted"]} retrieval={stats["retrieval"]} fallback={stats["fallback"]}')

total_time = time.time() - t0
print(f'\nDone in {total_time:.0f}s')
print(f'Color-adapted: {stats["adapted"]} ({100*stats["adapted"]/len(test):.1f}%)')
print(f'Retrieval only: {stats["retrieval"]} ({100*stats["retrieval"]/len(test):.1f}%)')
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
