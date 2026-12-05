"""Bounded reference for transactional greedy speculative decoding."""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Protocol


class Target(Protocol):
    """Single, prefilled sequence supporting a causal verify and prefix restore.

    The position is the number of tokens in the target state. Truncation must
    restore the KV state and the next-token prediction, including after a
    partially failed append or verify. Predictions must use the same greedy
    policy and tie breaking as a sequential decode over the same token prefix.
    """

    @property
    def position(self) -> int: ...

    @property
    def context_limit(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    def next_token(self) -> int:
        """Return the greedy prediction at the current position without appending."""
        ...

    def append(self, token: int) -> None:
        """Append one token and make its next-token prediction available."""
        ...

    def verify(self, candidates: tuple[int, ...]) -> Sequence[int]:
        """Append all candidates and return k+1 greedy predictions.

        Entry zero is before the first append. Entry i is after the first i
        candidates, with the same causal masking as sequential append.
        """
        ...

    def truncate(self, position: int) -> None:
        """Restore exactly the prefix at the specified position."""
        ...


@dataclass(frozen=True)
class Round:
    proposed: int
    accepted: int
    committed: tuple[int, ...]
    outcome: str


@dataclass(frozen=True)
class Result:
    tokens: tuple[int, ...]
    rounds: tuple[Round, ...]


def prompt_lookup(tokens: Sequence[int], max_ngram: int, limit: int, lookback: int) -> tuple[int, ...]:
    """Copy a known continuation of the longest suffix match in the window."""
    if limit <= 0 or max_ngram <= 0 or lookback <= 1:
        return ()
    window = tuple(tokens[-lookback:])
    for width in range(min(max_ngram, len(window) - 1), 0, -1):
        suffix = window[-width:]
        # A match must have at least one following token in the current history.
        for start in range(len(window) - width - 1, -1, -1):
            if window[start:start + width] == suffix:
                continuation = start + width
                return window[continuation:continuation + limit]
    return ()


def _validate_tokens(tokens: Collection[int], vocab_size: int) -> None:
    if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
        raise ValueError("Token outside target vocabulary")


def _restore(target: Target, position: int) -> None:
    target.truncate(position)
    if target.position != position:
        raise ValueError("Target failed to restore the requested position")


def _verify_round(target: Target, candidates: tuple[int, ...], budget: int,
                  eos_ids: frozenset[int]) -> Round:
    before = target.position
    try:
        first = target.next_token()
        _validate_tokens((first,), target.vocab_size)
        if not candidates:
            target.append(first)
            result = Round(0, 0, (first,), "greedy")
        else:
            predictions = target.verify(candidates)
            count = len(candidates)
            if (target.position != before + count or len(predictions) != count + 1 or
                    predictions[0] != first):
                raise ValueError("Target verify returned an inconsistent causal trace")
            _validate_tokens(predictions, target.vocab_size)
            accepted = next((i for i, token in enumerate(candidates)
                             if token != predictions[i]), count)
            if accepted < count:
                _restore(target, before + accepted)
                correction = predictions[accepted]
                if target.next_token() != correction:
                    raise ValueError("Target rollback did not restore the expected prediction")
                target.append(correction)
                result = Round(count, accepted, candidates[:accepted] + (correction,), "correction")
            elif candidates[-1] in eos_ids:
                result = Round(count, count, candidates, "eos")
            elif count == budget:
                result = Round(count, count, candidates, "limit")
            else:
                bonus = predictions[-1]
                target.append(bonus)
                result = Round(count, count, candidates + (bonus,), "bonus")
        if target.position != before + len(result.committed):
            raise ValueError("Target append did not commit the requested length")
        return result
    except BaseException:
        _restore(target, before)
        raise


def decode(target: Target, prompt: Sequence[int], max_new_tokens: int, *,
           eos_ids: Collection[int] = (), max_draft: int = 8, max_ngram: int = 4,
           lookback: int = 2048,
           proposer: Callable[[Sequence[int], int], Sequence[int]] | None = None) -> Result:
    """Generate greedily, using an optional draft with no authority over commits.

    The caller prefills this target with exactly prompt and owns the target
    exclusively until decode returns. A failed round restores its starting
    watermark. Earlier completed rounds remain committed.
    """
    if (not prompt or target.position != len(prompt) or target.position > target.context_limit or
            max_new_tokens < 0 or max_draft < 0 or max_ngram < 1 or lookback < 1):
        raise ValueError("Invalid prefill or decode limits")
    _validate_tokens(prompt, target.vocab_size)
    eos = frozenset(eos_ids)
    _validate_tokens(eos, target.vocab_size)
    history = list(prompt)
    generated = []
    rounds = []
    budget = min(max_new_tokens, target.context_limit - target.position)
    while budget:
        limit = min(budget, max_draft)
        offered = ()
        if limit:
            offered = (prompt_lookup(history, max_ngram, limit, lookback) if proposer is None
                       else proposer(tuple(history), limit))
        if len(offered) > limit:
            raise ValueError("Draft exceeded the requested length")
        _validate_tokens(offered, target.vocab_size)
        stop = next((i + 1 for i, token in enumerate(offered) if token in eos), len(offered))
        commit = _verify_round(target, tuple(offered[:stop]), budget, eos)
        rounds.append(commit)
        history.extend(commit.committed)
        generated.extend(commit.committed)
        budget -= len(commit.committed)
        if commit.committed[-1] in eos:
            break
    return Result(tuple(generated), tuple(rounds))
