"""Tests for the NSS write-back helpers of PredictionGTF.

`_write_chunk_labels` overwrites the flattened labels with the decoded
labels of the restrictive HMM, extending over free (label 0) positions
next to the transcript span. `_leading_true` and `_next_nss_tile` are
small helpers around it. Toy arrays only; positions are flattened, so a
flat position p lives at labels[p // T, p % T].
"""

import types

import numpy as np
import pytest

pytest.importorskip("bricks2marble")
pytest.importorskip("tensorflow")

from tiberius.eval_model_class import PredictionGTF


T = 10


def _empty(n_rows=4):
    return np.zeros((n_rows, T), dtype=np.int64)


def _decoded(chunk_len, genic_slices, width=None, pad=99):
    """Decoded labels: 0 everywhere except the given slices, which hold
    1, 2, 3, ... in order (so every genic position is distinct and nonzero).
    Returned as a (1, width) array; columns past chunk_len hold `pad`."""
    d = np.zeros(chunk_len, dtype=np.int64)
    v = 1
    for sl in genic_slices:
        for i in range(*sl.indices(chunk_len)):
            d[i] = v
            v += 1
    width = width or chunk_len
    out = np.full((1, width), pad, dtype=np.int64)
    out[0, :chunk_len] = d
    return out


# `_write_chunk_labels` only needs `_leading_true` from its instance.
_WRITER = types.SimpleNamespace(_leading_true=PredictionGTF._leading_true)


def _write(labels, labels_15, bounds, reversed_=False):
    return PredictionGTF._write_chunk_labels(
        _WRITER, labels, labels_15, bounds, T, reversed_,
    )


# ---------------------------------------------------------------- helpers

def test_leading_true_empty():
    assert PredictionGTF._leading_true(np.array([], dtype=bool)) == 0


def test_leading_true_all_true():
    assert PredictionGTF._leading_true(np.ones(5, dtype=bool)) == 5


def test_leading_true_mixed():
    m = np.array([True, True, False, True], dtype=bool)
    assert PredictionGTF._leading_true(m) == 2


def test_leading_true_first_false():
    m = np.array([False, True, True], dtype=bool)
    assert PredictionGTF._leading_true(m) == 0


@pytest.mark.parametrize(
    "tile,cap,expected",
    [
        (16384, 500040, 32768),
        (262144, 500040, 500040),   # capped, not 524288
        (500040, 500040, None),
        (16384, 65536, 32768),      # cap is itself a power of two
        (32768, 65536, 65536),
        (65536, 65536, None),
    ],
)
def test_next_nss_tile(tile, cap, expected):
    obj = types.SimpleNamespace(nss_patch_T_max=cap)
    assert PredictionGTF._next_nss_tile(obj, tile) == expected


# ------------------------------------------------------- _write_chunk_labels

def test_span_replaced_and_extended_into_free_flanks():
    # Chunk covers flat [10, 30); span [15, 22) -> rel [5, 12).
    # Decoded gene at rel [3, 15) = values 1..12, intergenic elsewhere.
    labels = _empty()
    labels.reshape(-1)[15:22] = 9  # old labels of the span
    dec = _decoded(20, [slice(3, 15)])
    edges = _write(labels, dec, [(10, 30, 15, 22)])

    expected = np.zeros(40, dtype=np.int64)
    expected[13:25] = np.arange(1, 13)  # span + 2 upstream + 3 downstream
    np.testing.assert_array_equal(labels.reshape(-1), expected)
    assert edges == []  # gene stops inside the chunk


def test_extension_stops_at_neighbour_gene_on_left():
    # Span rel [5, 12). Decoded gene rel [1, 15), but flat 13, 14
    # (rel 3, 4) already belong to another gene.
    labels = _empty()
    labels.reshape(-1)[15:22] = 9
    labels.reshape(-1)[13:15] = 5
    dec = _decoded(20, [slice(1, 15)])
    edges = _write(labels, dec, [(10, 30, 15, 22)])

    flat = labels.reshape(-1)
    np.testing.assert_array_equal(flat[13:15], [5, 5])  # neighbour intact
    np.testing.assert_array_equal(flat[10:13], [0, 0, 0])  # nothing past it
    # span + 3 free positions to the right: decoded rel 5..14 = values 5..14
    np.testing.assert_array_equal(flat[15:25], np.arange(5, 15))
    assert flat[25:].sum() == 0
    assert edges == []


def test_no_extension_towards_a_neighbour_the_decoded_gene_runs_into():
    # Span rel [5, 12). Decoded gene rel [3, 15) continues to the right
    # into a neighbour at flat 23 (rel 13), with one free position (22)
    # in between. Writing that position would fuse the two genes, so the
    # right side is not extended at all. The left side is free and gets
    # the decoded values 1, 2 (rel 3, 4).
    labels = _empty()
    labels.reshape(-1)[15:22] = 9
    labels.reshape(-1)[23] = 6
    dec = _decoded(20, [slice(3, 15)])  # values 1..12 at rel 3..14
    edges = _write(labels, dec, [(10, 30, 15, 22)])

    flat = labels.reshape(-1)
    assert flat[22] == 0  # gap kept intergenic
    assert flat[23] == 6  # neighbour untouched
    assert flat[24] == 0
    np.testing.assert_array_equal(flat[13:22], np.arange(1, 10))
    assert edges == []


def test_no_extension_towards_a_neighbour_on_the_left_with_a_gap():
    # Neighbour at flat 12 (rel 2); decoded gene rel [1, 15) runs into it
    # with two free positions (13, 14) in between: left side not extended.
    labels = _empty()
    labels.reshape(-1)[15:22] = 9
    labels.reshape(-1)[12] = 5
    dec = _decoded(20, [slice(1, 15)])  # values 1..14 at rel 1..14
    _write(labels, dec, [(10, 30, 15, 22)])

    flat = labels.reshape(-1)
    assert flat[12] == 5
    np.testing.assert_array_equal(flat[13:15], [0, 0])
    # span and the free right flank (rel 12..14) are written
    np.testing.assert_array_equal(flat[15:25], np.arange(5, 15))


def test_extension_allowed_when_decoded_gene_ends_before_a_neighbour():
    # Decoded gene rel [3, 13) ends at rel 12; the neighbour at flat 24
    # (rel 14) is separated by rel 13, which the decode leaves intergenic.
    labels = _empty()
    labels.reshape(-1)[15:22] = 9
    labels.reshape(-1)[24] = 6
    dec = _decoded(20, [slice(3, 13)])  # values 1..10 at rel 3..12
    _write(labels, dec, [(10, 30, 15, 22)])

    flat = labels.reshape(-1)
    np.testing.assert_array_equal(flat[13:23], np.arange(1, 11))
    assert flat[23] == 0
    assert flat[24] == 6

def test_decoded_intergenic_inside_span_is_written():
    # Old behaviour: inside the span the decoded labels always win, also 0.
    labels = _empty()
    labels.reshape(-1)[15:22] = 9
    dec = np.zeros((1, 20), dtype=np.int64)
    edges = _write(labels, dec, [(10, 30, 15, 22)])
    assert labels.sum() == 0
    assert edges == []


def test_outside_span_intergenic_decoded_never_written():
    # Old labels outside the span stay where the decoded gene ends.
    labels = _empty()
    labels.reshape(-1)[12] = 7  # lone label left of the decoded gene
    labels.reshape(-1)[27] = 3
    dec = _decoded(20, [slice(4, 12)])  # span rel [5, 12)
    _write(labels, dec, [(10, 30, 15, 22)])
    flat = labels.reshape(-1)
    assert flat[12] == 7 and flat[27] == 3
    assert flat[14] == 1  # rel 4 is the first decoded label


def test_edge_right_returns_entry_and_restores_exactly():
    # Chunk flat [5, 25), span [10, 15) -> rel [5, 10). Decoded gene runs
    # rel [3, 20) up to the chunk end; chunk_ce=25 < 40.
    labels = _empty()
    labels.reshape(-1)[10:15] = np.arange(11, 16)
    original = labels.copy()
    dec = _decoded(20, [slice(3, 20)])
    edges = _write(labels, dec, [(5, 25, 10, 15)])

    assert len(edges) == 1
    k, ws, we, before = edges[0]
    assert (k, ws, we) == (0, 8, 25)
    np.testing.assert_array_equal(
        before, [0, 0, 11, 12, 13, 14, 15] + [0] * 10
    )
    np.testing.assert_array_equal(labels.reshape(-1)[8:25], np.arange(1, 18))
    assert not np.array_equal(labels, original)

    fp = np.arange(ws, we)
    labels[fp // T, fp % T] = before
    np.testing.assert_array_equal(labels, original)


def test_edge_left_returns_entry_and_restores_exactly():
    # Chunk flat [15, 35), span [25, 30) -> rel [10, 15). Decoded gene
    # rel [0, 17) starts at the chunk start; chunk_cs=15 > 0.
    labels = _empty()
    labels.reshape(-1)[25:30] = np.arange(11, 16)
    original = labels.copy()
    dec = _decoded(20, [slice(0, 17)])
    edges = _write(labels, dec, [(15, 35, 25, 30)])

    assert len(edges) == 1
    k, ws, we, before = edges[0]
    assert (k, ws, we) == (0, 15, 32)
    expected_before = np.zeros(17, dtype=np.int64)
    expected_before[10:15] = np.arange(11, 16)
    np.testing.assert_array_equal(before, expected_before)
    np.testing.assert_array_equal(labels.reshape(-1)[15:32], np.arange(1, 18))

    fp = np.arange(ws, we)
    labels[fp // T, fp % T] = before
    np.testing.assert_array_equal(labels, original)


def test_no_edge_entry_when_chunk_starts_at_zero():
    # Gene reaches the left chunk edge but chunk_cs == 0: nothing to grow.
    labels = _empty()
    dec = _decoded(20, [slice(0, 12)])
    edges = _write(labels, dec, [(0, 20, 6, 10)])
    assert edges == []
    np.testing.assert_array_equal(labels.reshape(-1)[:12], np.arange(1, 13))
    assert labels.reshape(-1)[12:].sum() == 0


def test_no_edge_entry_when_chunk_ends_at_total_length():
    # Gene reaches the right chunk edge but chunk_ce == labels.size (40).
    labels = _empty()
    dec = _decoded(20, [slice(2, 20)])
    edges = _write(labels, dec, [(20, 40, 24, 30)])
    assert edges == []
    np.testing.assert_array_equal(labels.reshape(-1)[22:40], np.arange(1, 19))


def test_edge_index_refers_to_chunk_in_list():
    # Two chunks; only the second one reaches its edge.
    labels = _empty(6)
    d0 = _decoded(20, [slice(5, 10)])[0]
    d1 = _decoded(20, [slice(3, 20)])[0]
    labels_15 = np.stack([d0, d1])
    bounds = [(0, 20, 5, 10), (25, 45, 30, 35)]
    edges = _write(labels, labels_15, bounds)
    assert [e[0] for e in edges] == [1]
    assert (edges[0][1], edges[0][2]) == (28, 45)


def test_reversed_decoded_chunk_is_written_forward():
    # Forward pattern 1..8 at rel [4, 12); chunk flat [10, 30), span
    # [15, 20). Given reversed, with padding columns after the chunk.
    fwd = np.zeros(20, dtype=np.int64)
    fwd[4:12] = np.arange(1, 9)
    dec = np.full((1, 25), 99, dtype=np.int64)
    dec[0, :20] = fwd[::-1]

    labels = _empty()
    edges = _write(labels, dec, [(10, 30, 15, 20)], reversed_=True)

    expected = np.zeros(40, dtype=np.int64)
    expected[14:22] = np.arange(1, 9)
    np.testing.assert_array_equal(labels.reshape(-1), expected)
    assert edges == []


def test_chunk_spanning_window_boundary_writes_both_rows():
    # Chunk flat [7, 27) crosses rows 0|1 (boundary at 10) and 1|2.
    # Span [9, 14) -> rel [2, 7); decoded gene rel [1, 9) -> flat [8, 16).
    labels = _empty()
    dec = _decoded(20, [slice(1, 9)])
    edges = _write(labels, dec, [(7, 27, 9, 14)])

    np.testing.assert_array_equal(labels[0, 8:10], [1, 2])
    np.testing.assert_array_equal(labels[1, 0:6], [3, 4, 5, 6, 7, 8])
    assert labels[0, :8].sum() == 0
    assert labels[1, 6:].sum() == 0
    assert labels[2:].sum() == 0
    assert edges == []
