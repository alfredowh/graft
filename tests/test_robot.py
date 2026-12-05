"""The registered robots provide every call of the RobotCell interface."""

import inspect

from graft.robot import ROBOTS, RobotCell, robot_class

CALLS = [n for n, v in vars(RobotCell).items() if inspect.isfunction(v) and not n.startswith("_")]


def test_interface_lists_the_calls():
    needed = {"step", "tcp_pose", "to_base", "to_world", "objects", "release", "success"}
    assert needed <= set(CALLS)


def test_every_registered_robot_implements_the_interface():
    for name in ROBOTS:
        cls = robot_class(name)
        missing = [c for c in CALLS if not callable(getattr(cls, c, None))]
        assert not missing, (name, missing)
