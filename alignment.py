"""
Functions for imputing timestamps given unaligned message
transcripts and time-aligned ASR hypotheses.

Alignment is computed with the `process_words` function
from `jiwer`. The helper function `get_word_alignments`
converts the list of chunk-level alignments output by
`process_words` into a list of single-word-level alignments
while also keeping track of the message index and within-
message offset for each reference words.

Reference message <-> hypothesis word alignments handled by
`get_message_alignments_from_word_alignments`, which handles
trimming inserted hypothesis words between messages, and

"""

import string
from typing import Literal, NamedTuple

import numpy as np
from jiwer import process_words
from jiwer.process import AlignmentChunk

"""
Data models for string alignment.
"""


class RefMessages(NamedTuple):
    """
    List of ground truth message transcriptions for a conversation
    and start offsets for each message (for easy word<->message lookup).
    """

    messages: list[list[str]]
    start_offsets: list[int]


def ref_message_factory(ref_message_strs: list[str]) -> RefMessages:
    """
    Construct a `RefMessages` object from a list of message strings,
    imputing start offsets for each message.

    Args:
        ref_message_strs: list of strings, each string is a ground truth message
    Returns:
        `RefMessages` object with messages and start offsets
    """

    # exclude last message from cumsum since start offset for each message
    # is the sum of the length of all preceding messages excluding the current
    offsets = np.cumsum([len(message) for message in ref_message_strs[-1]])
    offsets = [0] + offsets.tolist()
    return RefMessages(messages=ref_message_strs, start_offsets=offsets)


class TimestampedMessage(NamedTuple):
    """
    Ground truth message with imputed timestamps.
    """

    message: str
    start: float
    end: float


class AlignedMessage(NamedTuple):
    """
    Ground truth message with aligned hypothesis word indices
    for beginning and end of message.
    """

    message: str
    start_index: int
    end_index: int


class HypWord(NamedTuple):
    """
    Time-aligned word hypothesis from ASR output.
    """

    word: str
    start: float
    end: float


def hyp_word_factory(hyp_words: list[dict[str, str | float]]) -> list[HypWord]:
    """
    Construct a list of `HypWord` objects from JSON data.
    """
    object_list = []
    for word_object in hyp_words:
        object_list.append(
            HypWord(
                word=word_object["word"],
                start=word_object["start"],
                end=word_object["end"],
            )
        )
    return object_list


AlignmentType = Literal["equal", "substitute"]


class RefHypWordAlignment(NamedTuple):
    """
    Alignment between word indices of a ground truth message
    to word indices of a predicted ASR hypothesis.

    Since ground truth transcripts are stored as a list of messages,
    contains an index `ref_word_index` indicating the absolute word index
    within the overall conversation transcript, `ref_word_offset` indicating
    the word index relative to the first word in the message, and
    `ref_message_index` indicating the index of the message in the list of
    messages.

    The `tag` attribute indicates the kind of alignment between the given words,
    "subsitute" or "equal" (since "delete" and "insert" are ignored).

    The `ref_word` and `hyp_word` are also stored for visibility and
    debugging.
    """

    ref_word_index: int
    ref_word: str
    ref_message_index: int
    ref_word_offset: int
    hyp_word_index: int
    hyp_word: str
    tag: AlignmentType


"""
String preprocessing functions
"""


def remove_punct(text: str) -> str:
    for p in string.punctuation:
        text = text.replace(p, "")
    return text


def normalize(text: str) -> str:
    text = remove_punct(text)
    text = text.lower()
    return text


def get_normalized_ref_text(ref_messages: RefMessages) -> str:
    """
    Apply `normalize` to every message in `ref_messages` and
    concatenate into a single string.
    """
    return " ".join(normalize(message) for message in ref_messages.messages)


def get_normalized_hyp_text(hyp_words: list[HypWord]) -> str:
    """
    Apply `normalize` to every word in `hyp_words` and
    concatenate into a single strings.
    """
    return " ".join(normalize(word.word) for word in hyp_words)


"""
String alignment functions
"""


def get_message_index_and_offset(
    ref_messages: RefMessages, word_index: int
) -> tuple[int, int]:
    """
    Given the absolute word index of a word in a list of ground truth messages,
    compute the index of the message the word belongs to as well as the relative
    index of the word within the message.

    Args:
        ref_messages: `RefMessages` object containing reference messages and
            message start offsets.
        word_index: integer indicating absolute index of a word in the reference
            text.

    Returns:
        message_index, word_offset: tuple[int,int] indicating index of message and
            index of word within message.
    """
    message_index = 0
    start_offset = ref_messages.start_offsets[message_index]
    while True:
        new_message_index = message_index + 1
        if new_message_index >= len(ref_messages.messages):
            break
        new_start_offset = ref_messages.start_offsets[new_message_index]
        if new_start_offset > word_index:
            break
        message_index = new_message_index
        start_offset = new_start_offset

    word_offset = word_index - start_offset
    return message_index, word_offset


def get_word_alignments(
    ref_messages: RefMessages, hyp_words: list[HypWord]
) -> list[RefHypWordAlignment]:
    """
    Computes optimal word alignments using jiwer.process_words
    and returns a list of word-to-word alignments with additional
    data indicating message index for ground truth (reference)
    transcriptions.

    Only considers "equal" and "substitute" alignment types,
    ignoring all "insert" and "delete" alignment types as these
    will not impact message boundaries (insertions at message
    boundaries are trimmed, and deletion alignments are redundant
    as the hypothesis word aligned with the deleted reference word
    will also be aligned with a reference word as a substitution,
    insertion, or equal).
    """
    ref_text = get_normalized_ref_text(ref_messages)
    hyp_text = get_normalized_hyp_text(hyp_words)

    ref_words = ref_text.split()
    hyp_word_strs = hyp_text.split()

    alignment_chunks = process_words(ref_text, hyp_text).alignments[0]
    word_alignments: list[RefHypWordAlignment] = []

    for chunk in alignment_chunks:
        if chunk.type in ("insert", "delete"):
            continue
        word_alignments.extend(
            get_alignments_from_chunk(chunk, ref_messages, ref_words, hyp_word_strs)
        )
    breakpoint()
    return word_alignments


def get_alignments_from_chunk(
    chunk: AlignmentChunk,
    ref_messages: RefMessages,
    ref_words: list[str],
    hyp_words: list[str],
) -> list[RefHypWordAlignment]:
    """
    Computes word-to-word alignments for a single alignment chunk output
    by `jiwer.process_words`.
    """
    align_type: AlignmentType = chunk.type

    ref_index_range = list(range(chunk.ref_start_idx, chunk.ref_end_idx))
    hyp_index_range = list(range(chunk.hyp_start_idx, chunk.hyp_end_idx))

    word_alignments: list[RefHypWordAlignment] = []

    assert len(ref_index_range) == len(hyp_index_range)
    for ref_i, hyp_i in zip(ref_index_range, hyp_index_range):
        message_i, message_offset = get_message_index_and_offset(ref_messages, ref_i)
        ref_word = ref_words[ref_i]
        hyp_word = hyp_words[hyp_i]
        word_alignments.append(
            RefHypWordAlignment(
                ref_word_index=ref_i,
                ref_message_index=message_i,
                ref_word_offset=message_offset,
                hyp_word_index=hyp_i,
                tag=align_type,
                ref_word=ref_word,
                hyp_word=hyp_word,
            )
        )
    return word_alignments


def get_message_alignments_from_word_alignments(
    word_alignments: list[RefHypWordAlignment],
    ref_messages: RefMessages,
) -> list[AlignedMessage]:
    """
    For a list of ref<->hyp word alignments, imputes the beginning and end hypothesis word
    index aligned to each ground truth message.

    Args:
        word_alignments: List of ref<->hyp word alignments returned by `get_word_alignments`
        ref_messages: `RefMessages` object

    Returns:
        aligned_messages: list[AlignedMessages] mapping the start and end of every message
            to a hypothesis word.
    """
    aligned_messages: list[AlignedMessage] = []
    num_skipped = 0
    curr_message_i = -1
    curr_message_start = None
    for i, aligned_word in enumerate(word_alignments):
        # indicates start of new message
        if aligned_word.ref_message_index > curr_message_i:
            curr_message_start = aligned_word.hyp_word_index
            message_delta = aligned_word.ref_message_index - curr_message_i
            num_skipped += message_delta - 1
            curr_message_i += message_delta

        next_word = word_alignments[i + 1] if i < len(word_alignments) - 1 else None
        if next_word is None or next_word.ref_message_index > curr_message_i:
            # indicates end of current message
            breakpoint()
            aligned_messages.append(
                AlignedMessage(
                    message=ref_messages[curr_message_i],
                    start_index=curr_message_start,
                    end_index=aligned_word.hyp_word_index,
                )
            )

    # sanity check: should have iterated through every message
    # and either appended or skipped
    assert len(aligned_messages) + num_skipped == len(ref_messages.messages)
    breakpoint()
    return aligned_messages


def get_timestamps_for_messages(
    aligned_messages: list[AlignedMessage], hyp_words: list[HypWord]
) -> list[TimestampedMessage]:
    """
    Given a list of aligned messages and a list of hypothesis words, return a list of
    timestamped messages with start and end times corresponding to the aligned hypothesis
    words.
    """
    timestamped_messages = []
    for aligned_message in aligned_messages:
        start_hyp_word = hyp_words[aligned_message.start_index]
        end_hyp_word = hyp_words[aligned_message.end_index]
        timestamped_messages.append(
            TimestampedMessage(
                message=aligned_message.message,
                start=start_hyp_word.start,
                end=end_hyp_word.end,
            )
        )
    return timestamped_messages


def align_json(json_data: dict) -> list[TimestampedMessage]:
    """
    Impute message start and end timestamps for a set of
    unaligned messages. Ingresses JSON data containing a
    list of ground truth messages and ASR hypotheses with
    time alignments at the word level.



    """
    ref_messages = json_data["ref"]
    ref_messages = ref_message_factory(ref_messages)
    hyp_words = json_data["hyp"]
    hyp_words = hyp_word_factory(hyp_words)

    word_alignments = get_word_alignments(ref_messages, hyp_words)
    message_alignments = get_message_alignments_from_word_alignments(
        word_alignments, ref_messages
    )
    timestamped_messages = get_timestamps_for_messages(message_alignments, hyp_words)

    return timestamped_messages
