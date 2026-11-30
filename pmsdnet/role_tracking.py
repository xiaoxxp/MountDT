"""Initialize and update independent trackers for the two mounting roles."""

ROLES = ("oestrus-1", "oestrus-2")


class RoleTracking:
    """Use a tracker factory whose instances implement initialize and update."""

    def __init__(self, first_frame, boxes, make_tracker):
        if set(boxes) != set(ROLES):
            raise ValueError("Supply one initial box for each of the two participant roles")
        self._trackers = {role: make_tracker() for role in ROLES}
        if self._trackers[ROLES[0]] is self._trackers[ROLES[1]]:
            raise ValueError("Each role requires an independent tracker instance")
        for role, tracker in self._trackers.items():
            tracker.initialize(first_frame, boxes[role])

    def update(self, frame):
        """Return the current box keyed by each cow's original role."""
        return {role: tracker.update(frame) for role, tracker in self._trackers.items()}
