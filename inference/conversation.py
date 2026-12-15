"""Conversation history and multimodal prompt construction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from vision.visual_context import VisualContext


@dataclass
class Message:
    role: str  # system | user | assistant
    content: str
    turn_id: Optional[int] = None
    interrupted: bool = False


@dataclass
class ConversationManager:
    system_prompt: str
    max_turns: int = 8
    history: list[Message] = field(default_factory=list)

    def build_messages(self, user_text: str, visual: Optional[VisualContext] = None,
                       direct_images: bool = False) -> list[dict]:
        """Return OpenAI-style messages for the next turn (history is not mutated)."""
        msgs: list[dict] = [{"role": "system", "content": self.system_prompt}]
        for m in self._window():
            content = m.content + (" [interrupted by user]" if m.interrupted else "")
            msgs.append({"role": m.role, "content": content})
        text = f'User said: "{user_text}"'
        if direct_images and visual is not None and visual.frames:
            # The images themselves are the evidence: say so, and never pair them with
            # a contradictory "vision unavailable" caption.
            n = len(visual.frames)
            desc = (f"{n} frame{'s' if n > 1 else ''} from the user's webcam {'are' if n > 1 else 'is'} "
                    f"attached{' (oldest first)' if n > 1 else ''}; answer visual questions only from "
                    f"what {'they show' if n > 1 else 'it shows'}, and say so if it is unclear")
            if visual.available and visual.caption_age_s is not None:
                desc += f". Earlier description: {visual.prompt_text()}"
            text = f"Visual context: {desc}\n" + text
        elif visual is not None:
            text = f"Visual context: {visual.prompt_text()}\n" + text
        if direct_images and visual is not None and visual.frames:
            msgs.append({"role": "user", "content": [{"type": "text", "text": text},
                                                      *visual.image_parts()]})
        else:
            msgs.append({"role": "user", "content": text})
        return msgs

    def _window(self) -> list[Message]:
        # keep the last N user/assistant pairs
        return self.history[-2 * self.max_turns:] if self.max_turns > 0 else []

    def add_user(self, text: str, turn_id: Optional[int] = None) -> None:
        self.history.append(Message("user", text, turn_id))
        self._trim()

    def add_assistant(self, text: str, turn_id: Optional[int] = None,
                      interrupted: bool = False) -> None:
        """Record what the assistant generated. Interrupted turns keep only the
        text produced before cancellation, flagged so the model knows."""
        if not text.strip() and not interrupted:
            return
        self.history.append(Message("assistant", text.strip() or "...", turn_id, interrupted))
        self._trim()

    def _trim(self) -> None:
        limit = 2 * self.max_turns + 2
        if len(self.history) > limit:
            del self.history[: len(self.history) - limit]

    def clear(self) -> None:
        self.history.clear()


class PhraseChunker:
    """Splits a token stream into speakable phrases for incremental TTS.

    The first phrase is flushed early (after ``first_words`` words or any
    clause punctuation) to minimise time-to-first-audio; later phrases break on
    sentence punctuation so prosody stays natural.
    """

    SENT = ".!?"
    CLAUSE = ",;:"

    def __init__(self, first_words: int = 6, max_words: int = 25) -> None:
        self.first_words = first_words
        self.max_words = max_words
        self._buf = ""
        self._emitted = 0

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            phrase = self._try_split()
            if phrase is None:
                break
            out.append(phrase)
        return out

    def _try_split(self) -> Optional[str]:
        buf = self._buf
        first = self._emitted == 0
        breaks = self.SENT + (self.CLAUSE if first else "")
        for i, ch in enumerate(buf):
            if ch in breaks and (i + 1 == len(buf) or buf[i + 1] == " "):
                if i + 1 == len(buf):
                    return None  # wait: might be "3." in "3.5" or an abbreviation
                return self._take(i + 1)
        limit = self.first_words if first else self.max_words
        complete = buf.split() if buf.endswith(" ") else buf.split()[:-1]
        if len(complete) >= limit:
            cut = len(buf) if buf.endswith(" ") else buf.rfind(" ")
            if cut > 0:
                return self._take(cut)
        return None

    def _take(self, n: int) -> Optional[str]:
        phrase, self._buf = self._buf[:n].strip(), self._buf[n:]
        if not phrase:
            return None
        self._emitted += 1
        return phrase

    def force_first(self, min_words: int = 3) -> Optional[str]:
        """Flush the first phrase early (called when the LLM is slow): cut at the
        last complete word if at least ``min_words`` complete words are buffered."""
        if self._emitted:
            return None
        complete = self._buf.split() if self._buf.endswith(" ") else self._buf.split()[:-1]
        if len(complete) < min_words:
            return None
        cut = len(self._buf) if self._buf.endswith(" ") else self._buf.rfind(" ")
        return self._take(cut)

    @property
    def first_emitted(self) -> bool:
        return self._emitted > 0

    def flush(self) -> Optional[str]:
        phrase, self._buf = self._buf.strip(), ""
        if phrase:
            self._emitted += 1
            return phrase
        return None
