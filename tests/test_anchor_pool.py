import random
from collections import Counter
from itertools import pairwise

from platos_cave.data.anchor_pool import AnchorSourceSpec, fill, interleave, render_conversation
from platos_cave.data.dedup import NgramIndex


def test_interleave_prefixes_are_balanced():
    groups = [[("a", i) for i in range(10)], [("b", i) for i in range(3)], [("c", i) for i in range(10)]]
    out = interleave(groups)
    assert len(out) == 23
    assert Counter(g for g, _ in out[:9]) == {"a": 3, "b": 3, "c": 3}
    # once a short group runs out, the others fill its place
    assert Counter(g for g, _ in out[:13]) == {"a": 5, "b": 3, "c": 5}


def test_ngram_index_matches_overlap_but_not_unrelated_text():
    question = "Which of the following is the body cavity that contains the pituitary gland in the human body"
    index = NgramIndex([question, "How do I kill a python process cleanly", "Hi"], n=13, min_words=6)
    assert index.contains("Background. " + question.upper() + "? A. Abdominal B. Cranial")
    assert index.contains("Quick one: how do I kill a Python process, cleanly?")
    assert not index.contains("The pituitary gland sits at the base of the brain.")
    assert not index.contains("Hi there, how are you today?")  # short prompts only match exactly
    assert index.contains("hi!")


def test_fill_handles_dotted_paths_lists_and_truncation():
    spec = AnchorSourceSpec(name="s", hf_id="x", family="f", render="template", strip_html=True)
    row = {"context": {"contexts": ["one <b>bold</b>", "two"]}, "question": "q" * 50}
    assert fill("{context.contexts}\n\nQ: {question}", row, spec, max_chars=10) == "one  bold\n\nQ: qqqqqqqqqq"


def test_conversation_cut_ends_on_a_user_turn_and_alternates():
    spec = AnchorSourceSpec(name="s", hf_id="x", family="f", render="conversation")
    turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i}"} for i in range(12)]
    for seed in range(20):
        kept = render_conversation(spec, {"messages": turns}, random.Random(seed), 100)
        roles = [t["role"] for t in kept]
        assert roles[0] == roles[-1] == "user" and 3 <= len(kept) <= 7  # past the first turn when possible
        assert all(a != b for a, b in pairwise(roles))
    broken = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    assert render_conversation(spec, {"messages": broken}, random.Random(0), 100) in (None, [broken[0]])
