"""Demonstrate independent state using synthetic pixel coordinates."""

from pmsdnet.role_tracking import RoleTracking


class SyntheticTracker:
    def initialize(self, frame, box):
        self.last_frame = frame
        self.box = box

    def update(self, frame):
        x, y, width, height = self.box
        self.box = (x + frame - self.last_frame, y, width, height)
        self.last_frame = frame
        return self.box


if __name__ == "__main__":
    boxes = {"oestrus-1": (10, 20, 30, 40), "oestrus-2": (43, 32, 38, 34)}
    tracking = RoleTracking(0, boxes, SyntheticTracker)
    for frame in (1, 2):
        print(f"Frame {frame}: {tracking.update(frame)}")
