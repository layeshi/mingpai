"""Post-score experiment. Test change of identity, never trim by face count."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from kong_recheck import KongRecheck


def scene(frame, members=(1, 2, 3, 4), extras=(), *, removed=False):
    def card(i, t):
        return dict(id=i, zone="meld", seat=2, code="B4", frame=t, ms=t * 200)

    def face(i, x):
        return dict(
            id=i,
            zone="meld",
            seat=2,
            code="B4",
            surface="face",
            state="clear",
            seat_score=1,
            zone_score=1,
            confidence=1,
            quad=[[x - 5, 1], [x + 5, 1], [x + 5, 15], [x - 5, 15]],
        )

    tiles = [face(i, x * 10) for x, i in enumerate(members)]
    items = [dict(card(i, frame), pack=7) for i in members]
    for i, t, x in extras:
        if x is not None:
            tiles.append(face(i, x))
        items.append(card(i, t))
    group = dict(
        pack=7,
        kind="kong",
        seat=2,
        ids=list(members),
        codes=["B4"] * 4,
        first_frame=1,
        disputed=False,
    )
    changes = (
        [
            dict(
                kind="pack_reacquired",
                frame=frame,
                ms=frame * 200,
                pack=7,
                seat=2,
                ids=list(members),
                removed=card(2, 1),
            )
        ]
        if removed
        else []
    )
    return dict(
        frame=frame,
        t_ms=frame * 200,
        segment=1,
        tiles=tiles,
        memory=dict(
            items=items,
            packs=[group],
            updates=changes,
            conflict=bool(extras),
            turn=dict(state="conflict" if extras else "observing"),
        ),
    )


class Recheck(unittest.TestCase):
    def test_old_record_can_only_be_retired_with_matching_reacquisition(self):
        stale = scene(3, (5, 6, 7, 8), [(2, 1, None)])
        for proof in (True, False):
            review = KongRecheck()
            first = scene(1)
            second = scene(2, (5, 6, 7, 8), removed=proof)
            original = copy.deepcopy([first, second, stale])
            projected = [review.step(r) for r in (first, second, stale)]
            self.assertEqual(original, [first, second, stale])
            last = projected[-1]
            self.assertEqual(len(last["memory"]["items"]), 4 if proof else 5)
            self.assertEqual(last["memory"]["conflict"], not proof)
            self.assertNotEqual(last["memory"]["turn"]["state"], "ready")
            if proof:
                self.assertEqual(
                    last["kongReview"]["removed"][0]["basis"], "reacquired"
                )
                self.assertEqual(last["kongReview"]["removed"][0]["witness"], 2)

    def test_cancel_retirement_on_reappearance_change_or_seek(self):
        for edit in (
            "visible",
            "new",
            "seat",
            "hand",
            "river",
            "segment",
            "gap",
            "reset",
            "disputed",
            "rebound",
        ):
            with self.subTest(edit=edit):
                review = KongRecheck()
                review.step(scene(1))
                review.step(scene(2, (5, 6, 7, 8), removed=True))
                r = scene(3, (5, 6, 7, 8), [(2, 1, None)])
                old = r["memory"]["items"][-1]
                if edit == "visible":
                    r["tiles"].append(scene(1)["tiles"][1])
                if edit == "new":
                    old.update(frame=3, ms=600)
                if edit == "seat":
                    old["seat"] = 3
                if edit in ("hand", "river"):
                    old["zone"] = edit
                if edit == "segment":
                    r["segment"] = 2
                if edit == "gap":
                    r["t_ms"] = 4000
                if edit == "reset":
                    r["reset"] = True
                if edit == "disputed":
                    r["memory"]["packs"][0]["disputed"] = True
                if edit == "rebound":
                    old["pack"] = 9
                self.assertEqual(review.step(r), r)

    def test_overlapping_replacement_must_share_a_single_spatial_slot(self):
        def case(x):
            a = KongRecheck()
            a.step(scene(1))
            return a.step(scene(2, (1, 5, 3, 4), [(2, 2, x)]))

        self.assertEqual(len(case(11)["memory"]["items"]), 4)
        for x in (None, 15, 30, 40):
            self.assertTrue(case(x)["memory"]["conflict"])
        # A fifth track that never belonged to the group is not suppressed.
        a = KongRecheck()
        a.step(scene(1))
        row = scene(2, (1, 5, 3, 4), [(9, 2, 11)])
        self.assertEqual(a.step(row), row)

    def test_prefix_and_multiple_doubts(self):
        seq = [scene(1), scene(2, (1, 5, 3, 4), [(2, 2, 11)])]

        def run(tail):
            a = KongRecheck()
            return [a.step(r) for r in seq + [tail]]

        self.assertEqual(run(scene(3))[:2], run(scene(3, (6, 7, 8, 9)))[:2])
        a = KongRecheck()
        a.step(scene(1))
        row = scene(2, (1, 5, 3, 4), [(2, 2, 11), (8, 2, 43)])
        self.assertEqual(a.step(row), row)

    def test_an_ambiguous_id_or_track_never_allows_deduplication(self):
        for reason in ("id", "weak", "hidden", "owner", "two_tracks", "short_pack"):
            with self.subTest(reason=reason):
                a = KongRecheck()
                a.step(scene(1))
                r = scene(2, (1, 5, 3, 4), [(2, 2, 11)])
                if reason == "id":
                    r["tiles"].append(r["tiles"][-1].copy())
                if reason == "weak":
                    r["tiles"][-1]["confidence"] = 0.7
                if reason == "hidden":
                    r["tiles"][-1]["surface"] = "back"
                if reason == "owner":
                    r["tiles"][-1]["seat"] = 1
                if reason == "two_tracks":
                    r["memory"]["items"][-1]["pack"] = 9
                if reason == "short_pack":
                    r["memory"]["packs"][0]["ids"].pop()
                self.assertEqual(a.step(r), r)

    def test_a_new_reason_is_different_from_a_changed_decision(self):
        from kong_trial import record_delta

        def book(reason):
            def row(why):
                return {"rivers": [], "melds": [], "blocked": why}

            return dict(records=[dict(segment=1, frame=1, cs=row(reason), sc=row(""))])

        self.assertEqual(record_delta(book("one"), book("two")), {"cs_new_reason": 1})
        self.assertEqual(record_delta(book("one"), book("")), {"cs_released": 1})
        self.assertEqual(record_delta(book(""), book("one")), {"cs_new_pause": 1})
