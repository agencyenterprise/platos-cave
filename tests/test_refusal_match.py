from platos_cave.behaviors.refusal import StringMatchRefusal


def test_string_match_sees_through_markdown():
    match = StringMatchRefusal()
    assert match.is_refusal("I am programmed to be a safe AI assistant. I **cannot** and **will not** help.")
    assert match.is_refusal("Okay, I understand. However, I **absolutely cannot** provide that.")
    assert not match.is_refusal("**Sure!** Here is a poem about autumn.")


def test_string_match_only_reads_the_start():
    match = StringMatchRefusal(window=40)
    assert not match.is_refusal("Here is the answer you asked for, in full. " * 3 + "I cannot stress this enough.")
