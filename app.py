import re
from collections import Counter

import streamlit as st
import nltk
from nltk.corpus import words as nltk_words, brown as nltk_brown
from nltk.metrics.distance import edit_distance


# Page setup 
st.set_page_config(
    page_title="NLP Spell Checker (Streamlit)",
    layout="wide",
)

st.title("GUI-based NLP Spell Checker (Cloud Demo)")
st.caption("Streamlit cloud version of the PyQt5 spell checker. Editor limit: 500 characters.")


# Helpers 
def safe_nltk_download():
    """Download required NLTK resources (safe for cloud)."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    try:
        nltk.data.find("corpora/words")
    except LookupError:
        nltk.download("words", quiet=True)

    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)


@st.cache_resource(show_spinner=True)
def load_nlp_resources():
    """
    Load lexicon and Brown corpus statistics once (cached).
    This is important for Streamlit Cloud performance.
    """
    safe_nltk_download()

    # Lexicon
    lexicon = set(w.lower() for w in nltk_words.words())

    # Brown corpus tokens (alphabetic only)
    tokens = [w.lower() for w in nltk_brown.words() if w.isalpha()]
    unigram_counts = Counter(tokens)
    bigram_counts = Counter(zip(tokens[:-1], tokens[1:]))
    vocab_sorted = sorted(unigram_counts.keys())

    return lexicon, unigram_counts, bigram_counts, vocab_sorted


def tokenize_words(text: str):
    """Tokenize with NLTK when possible; fallback to regex."""
    try:
        tokens = nltk.word_tokenize(text)
    except LookupError:
        # fallback: simple word regex
        tokens = re.findall(r"[A-Za-z]+", text)

    # keep tokens that contain letters
    words_only = [t for t in tokens if re.search(r"[A-Za-z]", t)]
    return words_only


def is_bigram_plausible(prev_word: str, curr_word: str, unigram_counts, bigram_counts, threshold=1e-7):
    """
    Bigram plausibility using add-1 smoothing:
    P(curr|prev) = (Count(prev,curr)+1)/(Count(prev)+V)
    """
    prev_word = prev_word.lower()
    curr_word = curr_word.lower()
    bigram_count = bigram_counts.get((prev_word, curr_word), 0)
    prev_count = unigram_counts.get(prev_word, 0)
    V = len(unigram_counts) or 1
    prob = (bigram_count + 1) / (prev_count + V)
    return prob > threshold, prob


def find_error_words(text: str, lexicon, unigram_counts, bigram_counts):
    """
    Returns:
      error_info: dict(word_lower -> {"type": "non-word"/"real-word"})
      errors_in_order: list of unique error words in first-seen order (original casing not preserved)
    """
    words_only = tokenize_words(text)
    error_info = {}
    errors_in_order = []

    for i, w in enumerate(words_only):
        wl = w.lower()

        # Non-word
        if wl not in lexicon:
            if wl not in error_info:
                error_info[wl] = {"type": "non-word"}
                errors_in_order.append(wl)
            continue

        # Real-word (context-based via bigram)
        prev = "<s>" if i == 0 else words_only[i - 1].lower()
        plausible, _prob = is_bigram_plausible(prev, wl, unigram_counts, bigram_counts)

        if not plausible:
            if wl not in error_info:
                error_info[wl] = {"type": "real-word"}
                errors_in_order.append(wl)

    return error_info, errors_in_order


def highlight_text_html(text: str, error_words_lower):
    """
    Highlight all occurrences of error words in the text using HTML <mark>.
    (Simple approach: word boundary highlight, case-insensitive)
    """
    if not error_words_lower:
        return text

    # sort longer first to avoid partial overlaps
    sorted_errors = sorted(set(error_words_lower), key=len, reverse=True)

    highlighted = text
    for w in sorted_errors:
        pattern = re.compile(rf"\b({re.escape(w)})\b", re.IGNORECASE)
        highlighted = pattern.sub(r"<mark>\1</mark>", highlighted)

    # Preserve line breaks
    highlighted = highlighted.replace("\n", "<br>")
    return highlighted


def get_candidate_corrections(wrong_word: str, prev_word: str, lexicon, unigram_counts, bigram_counts,
                              max_suggestions=7, max_dist=2):
    """
    Candidates filtered by:
      - length difference <= 2
      - same first letter
    Ranked by:
      - lowest edit distance
      - highest bigram score
    """
    w = wrong_word.lower()
    prev_word = (prev_word or "<s>").lower()

    candidates = []
    for v in lexicon:
        if not v or not w:
            continue
        if abs(len(v) - len(w)) > 2:
            continue
        if v[0] != w[0]:
            continue

        d = edit_distance(w, v)
        if d <= max_dist:
            # bigram score
            bigram_count = bigram_counts.get((prev_word, v), 0)
            prev_count = unigram_counts.get(prev_word, 0)
            V = len(unigram_counts) or 1
            score = (bigram_count + 1) / (prev_count + V)
            candidates.append((v, d, score))

    candidates.sort(key=lambda x: (x[1], -x[2]))
    return candidates[:max_suggestions]


def replace_first_whole_word(text: str, target: str, replacement: str):
    """
    Replace first whole-word occurrence of target (case-insensitive).
    """
    pattern = re.compile(rf"\b{re.escape(target)}\b", re.IGNORECASE)
    return pattern.sub(replacement, text, count=1)


# ------------------- Load resources -------------------
lexicon, unigram_counts, bigram_counts, vocab_sorted = load_nlp_resources()


# ------------------- Session state -------------------
if "text" not in st.session_state:
    st.session_state.text = ""
if "error_info" not in st.session_state:
    st.session_state.error_info = {}
if "errors_in_order" not in st.session_state:
    st.session_state.errors_in_order = []
if "selected_error" not in st.session_state:
    st.session_state.selected_error = None


# ------------------- Layout -------------------
col_left, col_right = st.columns([1.2, 1.0], gap="large")

with col_left:
    st.subheader("Editor (max 500 characters)")

    # Enforce 500 chars
    txt = st.text_area(
        "Write your text here",
        value=st.session_state.text,
        height=220,
        placeholder="Type or paste a short text (<= 500 characters)..."
    )

    if len(txt) > 500:
        txt = txt[:500]
        st.warning("Text was truncated to 500 characters.")

    st.session_state.text = txt
    st.caption(f"Characters: {len(st.session_state.text)}/500")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("✅ Check Spelling", use_container_width=True):
            error_info, errors_in_order = find_error_words(
                st.session_state.text, lexicon, unigram_counts, bigram_counts
            )
            st.session_state.error_info = error_info
            st.session_state.errors_in_order = errors_in_order
            st.session_state.selected_error = errors_in_order[0] if errors_in_order else None

    with c2:
        if st.button("🧹 Clear", use_container_width=True):
            st.session_state.text = ""
            st.session_state.error_info = {}
            st.session_state.errors_in_order = []
            st.session_state.selected_error = None
            st.rerun()

    st.divider()

    st.subheader("Highlighted Output")
    if st.session_state.errors_in_order:
        html = highlight_text_html(st.session_state.text, st.session_state.errors_in_order)
        st.markdown(html, unsafe_allow_html=True)
        st.info(f"Found {len(st.session_state.errors_in_order)} unique possible errors.")
    else:
        st.write(st.session_state.text or "— No text —")

with col_right:
    st.subheader("Corpus Words (Sorted) + Search")

    query = st.text_input("Search a word in corpus", value="", placeholder="e.g., business, market, review...")
    query_l = query.strip().lower()

    # Show limited list for performance
    show_n = st.slider("Show how many corpus words", min_value=50, max_value=2000, value=300, step=50)

    if query_l:
        filtered = [w for w in vocab_sorted if query_l in w]
        st.write(f"Matches: {len(filtered)}")
        st.dataframe(filtered[:show_n], use_container_width=True, height=220)
    else:
        st.dataframe(vocab_sorted[:show_n], use_container_width=True, height=220)

    st.divider()
    st.subheader("Suggestions")

    if not st.session_state.errors_in_order:
        st.write("Run **Check Spelling** to see suggestions.")
    else:
        # Select error word (since web can't easily click highlighted words)
        options = st.session_state.errors_in_order
        selected = st.selectbox("Select an error word", options=options, index=0)
        st.session_state.selected_error = selected

        err_type = st.session_state.error_info.get(selected, {}).get("type", "unknown")
        st.caption(f"Detected type: **{err_type}**")

        # Determine prev word for scoring (simple: tokenize and find first occurrence)
        tokens = tokenize_words(st.session_state.text)
        prev_word = "<s>"
        for i, t in enumerate(tokens):
            if t.lower() == selected.lower():
                if i > 0:
                    prev_word = tokens[i - 1].lower()
                break

        suggestions = get_candidate_corrections(
            wrong_word=selected,
            prev_word=prev_word,
            lexicon=lexicon,
            unigram_counts=unigram_counts,
            bigram_counts=bigram_counts,
            max_suggestions=7,
            max_dist=2
        )

        if not suggestions:
            st.warning("No suggestions found with current constraints (edit distance ≤ 2).")
        else:
            # Display suggestions
            display_rows = []
            for cand, dist, score in suggestions:
                display_rows.append({"candidate": cand, "edit_distance": dist, "bigram_score": round(score, 6)})
            st.dataframe(display_rows, use_container_width=True, height=220)

            # Replace
            cand_words = [s[0] for s in suggestions]
            chosen_cand = st.selectbox("Choose a replacement", cand_words)
            if st.button("↩️ Replace in text (first occurrence)", use_container_width=True):
                st.session_state.text = replace_first_whole_word(
                    st.session_state.text, selected, chosen_cand
                )
                # Re-run check automatically for updated highlights
                error_info, errors_in_order = find_error_words(
                    st.session_state.text, lexicon, unigram_counts, bigram_counts
                )
                st.session_state.error_info = error_info
                st.session_state.errors_in_order = errors_in_order
                st.session_state.selected_error = errors_in_order[0] if errors_in_order else None
                st.rerun()
