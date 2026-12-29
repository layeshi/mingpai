"""V21 experimental integration. Stages are enabled only after paired review."""

from joint_observer import ReviewObserver

ENABLED = ("occupancy", "meld")


def transforms(modes):
    if set(modes) - {"meld", "occupancy"}:
        raise ValueError("未知识别开关")
    steps = []
    # Occupancy reviews raw identities. Consolidating a meld first can
    # hide the contradictory, ungrouped readings needed to reject a ghost.
    if "occupancy" in modes:
        from occupancy_review import OccupancyReview

        steps.append(OccupancyReview())
    if "meld" in modes:
        from meld_evidence import MeldEvidence

        steps.append(MeldEvidence())
    return steps


class PublicObserver(ReviewObserver):
    def reset(self):
        super().reset()
        self.public_steps = transforms(ENABLED)

    def step(self, raw, image=None, reader=None):
        row = super().step(raw, image, reader)
        for stage in self.public_steps:
            row = stage.step(row)
        return row
