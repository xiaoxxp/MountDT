from lib.test.tracker.odtrack import ODTrack

ROLES = ("oestrus-1", "oestrus-2")


class RoleTracking:
    def __init__(self, first_frame, boxes, params):
        self.trackers = {role: ODTrack(params) for role in ROLES}
        for role, tracker in self.trackers.items():
            tracker.initialize(first_frame, {"init_bbox": boxes[role]})

    def update(self, frame):
        return {role: tracker.track(frame)["target_bbox"] for role, tracker in self.trackers.items()}
