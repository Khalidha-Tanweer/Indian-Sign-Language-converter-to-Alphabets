"""Stage 5: Mode-gated Letter, Word, Sentence, and Idle output assembly."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import get_close_matches
from typing import Callable, Optional, Sequence

from .types import AppMode, TemporalEvent, TranscriptState


@dataclass
class AssemblerConfig:
    """Boundary timeouts and optional post-processing hooks."""

    # Continuous hand absence that commits the active word (WORD & SENTENCE modes)
    word_gap_ms: int = 1200

    # Continuous hand absence that commits the active sentence (SENTENCE mode)
    sentence_gap_ms: int = 3000

    # Optional spell-checker toggle (always keep raw text visible alongside suggestions!)
    enable_word_suggestion: bool = True

    # Auto-capitalize and append period on sentence commit
    auto_format_sentence: bool = True


class SimpleLexicon:
    """Minimal pluggable spell-check suggester (replace with SymSpell/frequency list)."""

    def __init__(self, words: Optional[Sequence[str]] = None) -> None:
        self._words = sorted({w.upper() for w in (words or []) if w.isalpha()})

    def suggest(self, raw_word: str) -> str:
        w = raw_word.upper()
        if not w or not self._words or w in self._words:
            return w
        matches = get_close_matches(w, self._words, n=1, cutoff=0.72)
        return matches[0] if matches else w


DEFAULT_SAMPLE_LEXICON = (
    "A", "AM", "AND", "ARE", "AT", "BE", "BUT", "BY", "CAN", "COME", "DAY",
    "DO", "FOR", "FRIEND", "FROM", "GET", "GO", "GOOD", "HAVE", "HELLO", "HELP",
    "HERE", "HI", "HOW", "I", "IN", "IS", "IT", "LIKE", "LOVE", "ME", "MORE",
    "MY", "NAME", "NEED", "NO", "NOT", "NOW", "OF", "OK", "ON", "ONE", "PLEASE",
    "SEE", "SIGN", "SORRY", "TEST", "THANK", "THANKS", "THAT", "THE", "THIS",
    "TIME", "TO", "TODAY", "UP", "WANT", "WATER", "WE", "WHAT", "WHEN", "WHERE",
    "WHO", "WHY", "WITH", "WORD", "WORK", "YES", "YOU", "YOUR",
)


class TranscriptAssembler:
    """Applies ONLY the active mode's interpretation rules to temporal events."""

    def __init__(
        self,
        config: Optional[AssemblerConfig] = None,
        lexicon: Optional[SimpleLexicon] = None,
        sentence_refiner: Optional[Callable[[list[str]], str]] = None,
    ) -> None:
        self.cfg = config or AssemblerConfig()
        self.lexicon = lexicon or SimpleLexicon(DEFAULT_SAMPLE_LEXICON)
        self.sentence_refiner = sentence_refiner
        self.state = TranscriptState(mode=AppMode.LETTER)
        self._word_committed_for_gap = False
        self._sentence_committed_for_gap = False

    def set_mode(self, mode: AppMode, clear_buffers: bool = True) -> TranscriptState:
        """Switch active mode cleanly without leaking partial state across modes."""
        self.state.mode = mode
        if clear_buffers:
            self.clear()
        else:
            self._word_committed_for_gap = False
            self._sentence_committed_for_gap = False
        return self.state

    def clear(self) -> None:
        self.state.last_letter = ""
        self.state.current_word = ""
        self.state.current_word_suggestion = ""
        self.state.sentence_words.clear()
        self.state.last_committed_word = ""
        self.state.last_committed_sentence = ""
        self._word_committed_for_gap = False
        self._sentence_committed_for_gap = False

    def backspace(self) -> None:
        """Undo the most recent character (or word if current word buffer is empty)."""
        if self.state.mode == AppMode.IDLE:
            return
        if self.state.mode == AppMode.LETTER:
            self.state.last_letter = ""
            return
        if self.state.current_word:
            self.state.current_word = self.state.current_word[:-1]
            self._refresh_suggestion()
        elif self.state.mode == AppMode.SENTENCE and self.state.sentence_words:
            self.state.sentence_words.pop()

    def commit_word(self) -> Optional[str]:
        """Explicitly commit current_word (hotkey Space or word-boundary timeout)."""
        if self.state.mode not in (AppMode.WORD, AppMode.SENTENCE):
            return None
        raw = self.state.current_word.strip()
        if not raw:
            return None

        chosen = (
            self.lexicon.suggest(raw)
            if self.cfg.enable_word_suggestion
            else raw
        )
        self.state.last_committed_word = chosen
        self.state.raw_history.append(raw)
        self.state.current_word = ""
        self.state.current_word_suggestion = ""

        if self.state.mode == AppMode.SENTENCE:
            self.state.sentence_words.append(chosen)

        self._word_committed_for_gap = True
        return chosen

    def commit_sentence(self) -> Optional[str]:
        """Explicitly commit sentence_words (hotkey Enter or sentence-boundary timeout)."""
        if self.state.mode != AppMode.SENTENCE:
            return None
        # Flush any trailing active word first
        if self.state.current_word:
            self.commit_word()
        if not self.state.sentence_words:
            return None

        if self.sentence_refiner is not None:
            sentence = self.sentence_refiner(list(self.state.sentence_words))
        else:
            joined = " ".join(self.state.sentence_words)
            if self.cfg.auto_format_sentence:
                sentence = joined[0].upper() + joined[1:].lower() + "."
            else:
                sentence = joined

        self.state.last_committed_sentence = sentence
        self.state.completed_sentences.append(sentence)
        self.state.sentence_words.clear()
        self._sentence_committed_for_gap = True
        return sentence

    def _refresh_suggestion(self) -> None:
        if self.cfg.enable_word_suggestion and self.state.current_word:
            self.state.current_word_suggestion = self.lexicon.suggest(
                self.state.current_word
            )
        else:
            self.state.current_word_suggestion = ""

    def update(self, event: TemporalEvent) -> TranscriptState:
        """Process one TemporalEvent according to the active AppMode."""
        mode = self.state.mode
        if mode == AppMode.IDLE:
            return self.state

        # Any active hand resets gap-commit latches
        if event.hand_absent_ms == 0:
            self._word_committed_for_gap = False
            self._sentence_committed_for_gap = False

        # 1. Committed letter event
        if event.emitted_letter is not None:
            letter = event.emitted_letter
            self.state.last_letter = letter
            if mode == AppMode.LETTER:
                self.state.raw_history.append(letter)
            elif mode in (AppMode.WORD, AppMode.SENTENCE):
                self.state.current_word += letter
                self._refresh_suggestion()

        # 2. Automatic boundary detection on sustained hand absence
        if mode in (AppMode.WORD, AppMode.SENTENCE):
            if (
                event.hand_absent_ms >= self.cfg.word_gap_ms
                and self.state.current_word
                and not self._word_committed_for_gap
            ):
                self.commit_word()

        if mode == AppMode.SENTENCE:
            if (
                event.hand_absent_ms >= self.cfg.sentence_gap_ms
                and self.state.sentence_words
                and not self._sentence_committed_for_gap
            ):
                self.commit_sentence()

        return self.state
