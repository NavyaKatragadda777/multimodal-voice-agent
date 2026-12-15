"""Conversation context and phrase chunking tests."""
from __future__ import annotations

from benchmarks.fixtures import scene_image
from inference.conversation import ConversationManager, PhraseChunker
from vision.frame_filter import FrameFilter
from vision.visual_context import VisualContext


def test_build_messages_includes_system_history_and_visual():
    c = ConversationManager("SYS", max_turns=4)
    c.add_user("hi", 1)
    c.add_assistant("hello there", 1)
    msgs = c.build_messages("what do you see?", VisualContext("a red mug on a desk", True))
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1]["content"] == "hi" and msgs[2]["content"] == "hello there"
    assert "a red mug" in msgs[-1]["content"] and "what do you see?" in msgs[-1]["content"]
    assert len(c.history) == 2  # build_messages does not mutate history


def test_history_is_trimmed():
    c = ConversationManager("SYS", max_turns=2)
    for i in range(10):
        c.add_user(f"u{i}")
        c.add_assistant(f"a{i}")
    msgs = c.build_messages("next")
    contents = [m["content"] for m in msgs[1:-1]]
    assert contents == ["u8", "a8", "u9", "a9"]


def test_interrupted_reply_is_flagged():
    c = ConversationManager("SYS")
    c.add_user("tell me a long story")
    c.add_assistant("Once upon a", interrupted=True)
    msgs = c.build_messages("actually stop")
    assert "[interrupted by user]" in msgs[2]["content"]
    c.add_assistant("", interrupted=False)  # empty, non-interrupted => ignored
    assert len(c.history) == 2


def test_direct_image_mode_attaches_frames():
    ff = FrameFilter()
    ff.process(scene_image(1, 0), 0.0)
    vis = VisualContext("x", True, frames=ff.buffer.select_frames(1))
    msgs = ConversationManager("S").build_messages("look", vis, direct_images=True)
    parts = msgs[-1]["content"]
    assert parts[0]["type"] == "text" and parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_chunker_flushes_first_phrase_early():
    ch = PhraseChunker(first_words=4)
    out = []
    for tok in "Sure I can help you with that today because".split(" "):
        out += ch.feed(tok + " ")
    assert out[0] == "Sure I can help"


def test_chunker_splits_on_punctuation_and_flushes():
    ch = PhraseChunker(first_words=50)
    out = []
    for tok in ["Hi", " there,", " friend.", " How", " are", " you?", " Fine"]:
        out += ch.feed(tok)
    out.append(ch.flush())
    assert out == ["Hi there,", "friend.", "How are you?", "Fine"]


def test_chunker_does_not_split_decimal_numbers():
    ch = PhraseChunker(first_words=50)
    out = []
    for tok in ["It", " costs", " 3", ".", "5", " dollars", "."]:
        out += ch.feed(tok)
    out.append(ch.flush())
    assert out == ["It costs 3.5 dollars."]
