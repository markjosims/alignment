import json

from alignment import (
    align_json,
    get_message_alignments_from_word_alignments,
    get_timestamps_for_messages,
    get_word_alignments,
    hyp_word_factory,
    ref_message_factory,
)

json_path = "test_cases.json"


def load_json_data():
    with open(json_path, "r") as f:
        data = json.load(f)
    return data


def test_word_alignments():
    json_data = load_json_data()
    ref_messages = ref_message_factory(json_data["ref"])
    hyp_words = hyp_word_factory(json_data["hyp"])
    word_alignments = get_word_alignments(ref_messages, hyp_words)

    assert word_alignments[0].ref_word_index == 0
    assert word_alignments[0].ref_word == "this"
    assert word_alignments[0].ref_message_index == 0
    assert word_alignments[0].ref_word_offset == 0
    assert word_alignments[0].hyp_word_index == 1
    assert word_alignments[0].hyp_word == "this"

    assert word_alignments[1].ref_word_index == 1
    assert word_alignments[1].ref_word == "is"
    assert word_alignments[1].ref_message_index == 0
    assert word_alignments[1].ref_word_offset == 1
    assert word_alignments[1].hyp_word_index == 2
    assert word_alignments[1].hyp_word == "is"

    assert word_alignments[2].ref_word_index == 2
    assert word_alignments[2].ref_word == "a"
    assert word_alignments[2].ref_message_index == 0
    assert word_alignments[2].ref_word_offset == 2
    assert word_alignments[2].hyp_word_index == 3
    assert word_alignments[2].hyp_word == "a"

    assert word_alignments[3].ref_word_index == 3
    assert word_alignments[3].ref_word == "sentence"
    assert word_alignments[3].ref_message_index == 0
    assert word_alignments[3].ref_word_offset == 3
    assert word_alignments[3].hyp_word_index == 4
    assert word_alignments[3].hyp_word == "sentence"

    assert word_alignments[4].ref_word_index == 4
    assert word_alignments[4].ref_word == "this"
    assert word_alignments[4].ref_message_index == 1
    assert word_alignments[4].ref_word_offset == 0
    assert word_alignments[4].hyp_word_index == 5
    assert word_alignments[4].hyp_word == "this"

    assert word_alignments[5].ref_word_index == 5
    assert word_alignments[5].ref_word == "is"
    assert word_alignments[5].ref_message_index == 1
    assert word_alignments[5].ref_word_offset == 1
    assert word_alignments[5].hyp_word_index == 6
    assert word_alignments[5].hyp_word == "is"

    assert word_alignments[6].ref_word_index == 6
    assert word_alignments[6].ref_word == "is"
    assert word_alignments[6].ref_message_index == 1
    assert word_alignments[6].ref_word_offset == 2
    assert word_alignments[6].hyp_word_index == 7
    assert word_alignments[6].hyp_word == "is"

    assert word_alignments[7].ref_word_index == 7
    assert word_alignments[7].ref_word == "also"
    assert word_alignments[7].ref_message_index == 1
    assert word_alignments[7].ref_word_offset == 3
    assert word_alignments[7].hyp_word_index == 8
    assert word_alignments[7].hyp_word == "also"

    assert word_alignments[8].ref_word_index == 8
    assert word_alignments[8].ref_word == "a"
    assert word_alignments[8].ref_message_index == 1
    assert word_alignments[8].ref_word_offset == 4
    assert word_alignments[8].hyp_word_index == 9
    assert word_alignments[8].hyp_word == "a"

    assert word_alignments[9].ref_word_index == 9
    assert word_alignments[9].ref_word == "sentence"
    assert word_alignments[9].ref_message_index == 1
    assert word_alignments[9].ref_word_offset == 5
    assert word_alignments[9].hyp_word_index == 9
    assert word_alignments[9].hyp_word == "sentence"

    assert len(word_alignments) == 9


def test_sample_message():
    json_data = load_json_data()
    timestamped_messages = align_json(json_data)

    assert len(timestamped_messages) == 2
    assert timestamped_messages[0].start == 0.2
    assert timestamped_messages[0].end == 0.6

    assert timestamped_messages[1].start == 0.7
    assert timestamped_messages[1].end == 1.0


if __name__ == "__main__":
    main()
