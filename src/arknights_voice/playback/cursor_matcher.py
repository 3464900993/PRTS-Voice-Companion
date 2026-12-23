"""Context cursor-window cache matcher with multi-candidate narrowing and 3-miss auto-unlock (Spec §5.3)."""
from __future__ import annotations

from dataclasses import dataclass, field

from rapidfuzz import fuzz

from arknights_voice.shared.models import CacheLineRecord, MatchResult
from arknights_voice.shared.normalize import normalize_speaker, normalize_text
from arknights_voice.storage.cache_store import CacheStore


@dataclass
class StageLockState:
    locked_stage_id: str | None = None
    last_line_index: int = -1
    consecutive_cursor_misses: int = 0
    # Candidate stage_id -> last matched line_index during multi-candidate narrowing
    candidate_stages: dict[str, int] = field(default_factory=dict)
    manual_locked: bool = False


class CursorCacheMatcher:
    """Matches OCR (speaker, text) against SQLite cache_lines with [+1, +15] cursor window."""

    WINDOW_AHEAD = 15
    FUZZY_THRESHOLD = 0.85
    AUTO_UNLOCK_MISSES = 3

    def __init__(self, cache_store: CacheStore, doctor_nickname: str = "") -> None:
        self.cache_store = cache_store
        self.doctor_nickname = doctor_nickname
        self.state = StageLockState()

    def set_doctor_nickname(self, nickname: str) -> None:
        self.doctor_nickname = nickname or ""

    def set_manual_stage(self, stage_id: str | None) -> None:
        """Manually override / lock current stage from floating drawer UI."""
        if not stage_id:
            self.reset()
            return
        self.state = StageLockState(
            locked_stage_id=stage_id,
            last_line_index=-1,
            consecutive_cursor_misses=0,
            candidate_stages={},
            manual_locked=True,
        )

    def reset(self) -> None:
        self.state = StageLockState()

    @staticmethod
    def _similarity(query_text: str, rec: CacheLineRecord, query_speaker: str) -> float:
        if not query_text or not rec.text_norm:
            return 0.0
        if query_text == rec.text_norm:
            base = 1.0
        else:
            base = fuzz.ratio(query_text, rec.text_norm) / 100.0
        # Slight tie-break preference when speaker also matches
        if query_speaker and rec.speaker_norm == query_speaker:
            return min(1.0, base + 0.02) if base >= 0.85 else base
        if query_speaker and rec.speaker_norm and rec.speaker_norm != query_speaker:
            return max(0.0, base - 0.04)
        return base

    def _best_in_records(
        self,
        records: list[CacheLineRecord],
        text_norm: str,
        speaker_norm: str,
    ) -> tuple[CacheLineRecord, float, bool] | None:
        """Return (best_record, score, is_exact) above FUZZY_THRESHOLD, or None."""
        best_rec: CacheLineRecord | None = None
        best_score = -1.0
        best_exact = False
        for rec in records:
            exact = rec.text_norm == text_norm and (
                not speaker_norm or not rec.speaker_norm or rec.speaker_norm == speaker_norm
            )
            score = self._similarity(text_norm, rec, speaker_norm)
            if exact:
                score = 1.01 if (speaker_norm and rec.speaker_norm == speaker_norm) else 1.0
            if score > best_score:
                best_score = score
                best_rec = rec
                best_exact = exact
        if best_rec is None or best_score < self.FUZZY_THRESHOLD:
            return None
        return best_rec, min(1.0, best_score), best_exact

    def match(self, speaker: str, text: str) -> MatchResult | None:
        """Match an OCR utterance to a cached DONE record and update stage lock state."""
        speaker_norm = normalize_speaker(speaker)
        text_norm = normalize_text(text, doctor_nickname=self.doctor_nickname)
        if not text_norm:
            return None

        # Path A: Locked to a stage_id -> search cursor window [+1, +15] first
        if self.state.locked_stage_id is not None:
            stage_id = self.state.locked_stage_id
            start_idx = self.state.last_line_index + 1
            end_idx = start_idx + self.WINDOW_AHEAD - 1
            window_recs = self.cache_store.get_stage_window(stage_id, start_idx, end_idx, only_done=True)
            hit = self._best_in_records(window_recs, text_norm, speaker_norm)
            if hit is not None:
                rec, score, is_exact = hit
                self.state.last_line_index = rec.line_index
                self.state.consecutive_cursor_misses = 0
                return MatchResult(
                    record=rec,
                    score=score,
                    match_kind="cursor_exact" if is_exact else "cursor_fuzzy",
                )

            # Cursor window missed
            self.state.consecutive_cursor_misses += 1

            # Auto-unlock after 3 consecutive cursor-window misses (unless manually pinned? Even manual unlock if 3 misses?
            # Spec §5.3: 连续 3 句未命中游标窗口时自动解锁并重新跨关匹配)
            if self.state.consecutive_cursor_misses >= self.AUTO_UNLOCK_MISSES:
                self.reset()
                return self._match_unlocked(speaker_norm, text_norm)

            # Fallback within current stage globally (Spec §5.3)
            stage_recs = self.cache_store.get_stage_lines(stage_id, only_done=True)
            global_hit = self._best_in_records(stage_recs, text_norm, speaker_norm)
            if global_hit is not None:
                rec, score, _ = global_hit
                self.state.last_line_index = rec.line_index
                return MatchResult(record=rec, score=score, match_kind="stage_global")

            return None

        # Path B: Unlocked -> candidate narrowing or cross-stage discovery
        return self._match_unlocked(speaker_norm, text_norm)

    def _match_unlocked(self, speaker_norm: str, text_norm: str) -> MatchResult | None:
        # Step 1: If we already have multiple candidate stages from line 1, narrow them down!
        if self.state.candidate_stages:
            surviving: dict[str, tuple[CacheLineRecord, float, bool]] = {}
            for cand_stage, prev_idx in self.state.candidate_stages.items():
                win = self.cache_store.get_stage_window(
                    cand_stage, prev_idx + 1, prev_idx + self.WINDOW_AHEAD, only_done=True
                )
                hit = self._best_in_records(win, text_norm, speaker_norm)
                if hit is not None:
                    surviving[cand_stage] = hit

            if len(surviving) == 1:
                only_stage, (rec, score, is_exact) = next(iter(surviving.items()))
                self.state.locked_stage_id = only_stage
                self.state.last_line_index = rec.line_index
                self.state.consecutive_cursor_misses = 0
                self.state.candidate_stages.clear()
                return MatchResult(
                    record=rec,
                    score=score,
                    match_kind="cursor_exact" if is_exact else "cursor_fuzzy",
                )
            elif len(surviving) > 1:
                # Narrowed subset still > 1: keep surviving candidates and return highest scoring
                self.state.candidate_stages = {st: hit[0].line_index for st, hit in surviving.items()}
                best_stage, (rec, score, _) = max(surviving.items(), key=lambda kv: kv[1][1])
                return MatchResult(record=rec, score=score, match_kind="cross_stage_candidate")
            else:
                # None of previous candidates continued matching -> clear and run fresh cross-stage scan
                self.state.candidate_stages.clear()

        # Step 2: Fresh cross-stage search (exact index first, then fuzzy fallback)
        exact_hits = self.cache_store.find_exact_across_stages(text_norm, speaker_norm=speaker_norm or None, only_done=True)
        if not exact_hits and speaker_norm:
            exact_hits = self.cache_store.find_exact_across_stages(text_norm, speaker_norm=None, only_done=True)

        per_stage: dict[str, tuple[CacheLineRecord, float]] = {}
        if exact_hits:
            for rec in exact_hits:
                score = 1.0 if (not speaker_norm or rec.speaker_norm == speaker_norm) else 0.96
                prev = per_stage.get(rec.stage_id)
                if prev is None or score > prev[1]:
                    per_stage[rec.stage_id] = (rec, score)
        else:
            # Fuzzy scan over cached DONE records
            all_done = self.cache_store.list_done_records()
            for rec in all_done:
                score = self._similarity(text_norm, rec, speaker_norm)
                if score >= self.FUZZY_THRESHOLD:
                    prev = per_stage.get(rec.stage_id)
                    if prev is None or score > prev[1]:
                        per_stage[rec.stage_id] = (rec, score)

        if not per_stage:
            return None

        if len(per_stage) == 1:
            only_stage, (rec, score) = next(iter(per_stage.items()))
            self.state.locked_stage_id = only_stage
            self.state.last_line_index = rec.line_index
            self.state.consecutive_cursor_misses = 0
            self.state.candidate_stages.clear()
            return MatchResult(record=rec, score=score, match_kind="cross_stage_locked")

        # Multiple stages matched -> keep candidates for lines 2-3 narrowing (Spec §5.3)
        self.state.candidate_stages = {st: pair[0].line_index for st, pair in per_stage.items()}
        _, (best_rec, best_score) = max(per_stage.items(), key=lambda kv: kv[1][1])
        return MatchResult(record=best_rec, score=best_score, match_kind="cross_stage_candidate")
