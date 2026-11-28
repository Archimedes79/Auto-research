"""The refusal of the lane problem: a user input or a stored file that a module does not accept (an argument, a config, a stored file, a path) raises
`LaneError` with a message that names the problem; it stays under `python -O`, where an assert would be removed. Internal invariants stay asserts."""


class LaneError(ValueError):
    """an argument, a config, a stored file or a path that is refused; the message names it"""
