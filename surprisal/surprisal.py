"""
This module implements the SurprisalArray interface, which is the main container class
for outputs produced by models.

A `SurprisalArray` is a container for a sequence of surprisal values, each associated with
a token in the input sequence. In the case of HuggingFace models, the tokens are
defined using the model's tokenizer. In the case of n-gram models, the tokens are
typically the result of whitespace-tokenization. Whitespace-tokenized text is packaged
as a `CustomEncoding` object, which tries to duck-type a HuggingFace `Encoding` object
for all relevant methods needed in `surprisal`.
"""

import typing
import logging
from functools import partial

import numpy as np
from surprisal.utils import hf_pick_matching_token_ixs
from surprisal.interface import CustomEncoding, SurprisalArray, SurprisalQuantity
import tokenizers

logger = logging.getLogger(name="surprisal")


###############################################################################
### surprisal container classes
###############################################################################


class HuggingFaceSurprisal(SurprisalArray):
    """
    Container class for surprisal values produced by HuggingFace models.
    """

    def __init__(
        self,
        tokens: typing.Union["tokenizers.Encoding", CustomEncoding],
        surprisals: np.ndarray,
        entropies: typing.Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()

        self._tokens: typing.Union["tokenizers.Encoding", CustomEncoding] = tokens
        self._surprisals = surprisals.astype(SurprisalQuantity)
        if entropies is not None and len(entropies) != len(surprisals):
            raise ValueError(
                f"entropies (len {len(entropies)}) must be the same length as "
                f"surprisals (len {len(surprisals)})"
            )
        self._entropies = entropies

    @property
    def tokens(self):
        return self._tokens.tokens

    @property
    def surprisals(self) -> np.typing.NDArray[SurprisalQuantity]:
        return self._surprisals

    @property
    def entropies(self) -> typing.Optional[np.ndarray]:
        """
        Entropy (nats) of the predictive distribution at each token, aligned with `surprisals`.
        `None` if the model was run without `compute_entropy=True`.
        """
        return self._entropies

    def __iter__(self) -> typing.Tuple[str, SurprisalQuantity]:
        return zip(self.tokens, self.surprisals)

    def entropy(
        self,
        slctup: typing.Tuple[typing.Union[slice, int], str],
        agg: str = "sum",
    ) -> float:
        """Returns the entropy aggregated over a character or word span.

        Takes the same `(slc, slctype)` argument as `__getitem__` (a bare slice/int is
        treated as a character span). Entropy is a per-token quantity, so spans covering
        multiple tokens are aggregated with `agg`: "sum" (total uncertainty over the span's
        tokens, parallel to how surprisal is summed), "mean", or "first" (entropy at the
        first token of the span, i.e. uncertainty *before* the span begins to be revealed).
        """
        if self._entropies is None:
            raise ValueError(
                "entropies were not computed; call `surprise(..., compute_entropy=True)`"
            )
        if agg not in ("sum", "mean", "first"):
            raise ValueError(f"agg must be 'sum', 'mean' or 'first', got {agg!r}")

        try:
            slc, slctype = slctup
            if slctype not in ("word", "char"):
                raise ValueError(f"unrecognized slice type {slctype}")
        except TypeError:
            slc, slctype = slctup, "char"
        if isinstance(slc, int):
            slc = slice(slc, slc + 1)

        token_slc = hf_pick_matching_token_ixs(self._tokens, slc, span_type=slctype)
        vals = self._entropies[token_slc]
        if agg == "first":
            return float(vals[0])
        return float(vals.sum() if agg == "sum" else vals.mean())

    def __getitem__(
        self, slctup: typing.Tuple[typing.Union[slice, int], str]
    ) -> SurprisalQuantity:
        """Returns the aggregated surprisal over a character

        Args:
            slctup (typing.Tuple[typing.Union[slice, int], str]):
                `(slc, slctype) = slctup`: a tuple of a `slc` (slice) and a `slctype` (str).
                `slc` gives the slice of the original string we want to aggregate surprisal over.
                `slctype` indicates if it should be a "char" slice or a "word" slice.
                if a character falls inside a token, then that entire token is included.

        Returns:
            float: the aggregated surprisal over the word span
        """
        try:
            slc, slctype = slctup
            if slctype not in ("word", "char"):
                raise ValueError(f"unrecognized slice type {slctype}")
        except TypeError:
            slc, slctype = slctup, "char"

        if slctype == "char":
            fn = partial(hf_pick_matching_token_ixs, span_type="char")
        else:  # if slctype == "word": # we already did error handling up above
            fn = partial(hf_pick_matching_token_ixs, span_type="word")

        if isinstance(slc, int):
            slc = slice(slc, slc + 1)

        token_slc = fn(self._tokens, slc)
        return SurprisalQuantity(
            self.surprisals[token_slc].sum(), " ".join(self.tokens[token_slc])
        )


class NGramSurprisal(HuggingFaceSurprisal):
    """
    Container class for surprisal values produced by n-gram models.
    """

    def __init__(
        self,
        tokens: CustomEncoding,
        surprisals: np.ndarray,
    ) -> None:
        super().__init__(tokens, surprisals.astype(SurprisalQuantity))

    def __getitem__(
        self, slctup: typing.Tuple[typing.Union[slice, int], typing.Optional[str]]
    ):
        """Returns the aggregated surprisal over a character

        Args:
            slctup (typing.Tuple[typing.Union[slice, int], str]):
                `(slc, slctype) = slctup`: a tuple of a `slc` (slice) and a `slctype` (str).
                `slc` gives the slice of the original string we want to aggregate surprisal over.
                `slctype` indicates if it should be a "char" slice or a "word" slice.
                if a character falls inside a token, then that entire token is included.

        Returns:
            float: the aggregated surprisal over the word span
        """
        try:
            slc, slctype = slctup
            if slctype not in ("word", "char"):
                raise ValueError(f"unrecognized slice type {slctype}")
        except TypeError:
            # slctup is not a tuple, but just a slice or int
            slc, slctype = slctup, "char"

        if slctype == "char":
            raise NotImplementedError(
                'NGramSurprisal currently only supports "word" spans'
            )
            # fn = partial(hf_pick_matching_token_ixs, span_type="char")
        if slctype == "word":
            token_slc = slc
        else:
            token_slc = None

        if isinstance(slc, int):
            slc = slice(slc, slc + 1)

        return SurprisalQuantity(
            self.surprisals[token_slc].sum(), " ".join(self.tokens[token_slc])
        )


# class PCFGSurprisal(SurprisalArray):
#     ...
