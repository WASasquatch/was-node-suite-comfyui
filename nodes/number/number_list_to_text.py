"""Write a list of numbers out as one line of text."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import LIST, NUMBER

#: Display name, written into the messages this node raises.
NAME = "Number List to Text"

#: Most decimal places a value is written to.
MAX_DECIMALS = 12


def _flatten(value, into: list) -> None:
    """Add every number ``value`` holds to ``into``, in order, opening lists and tensors."""
    if value is None:
        return
    if hasattr(value, "tolist") and not isinstance(value, (int, float, bool)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            _flatten(item, into)
        return
    into.append(value)


def _written(value, decimals: int) -> str:
    """One value as text, rounded to ``decimals`` places, or as it came when below 0."""
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = value
    else:
        text = str(value).strip()
        try:
            number = int(text) if text.lstrip("+-").isdigit() else float(text)
        except ValueError:
            raise ValueError(
                f"{NAME} was given {value!r}, which is not a number. Wire in INT, FLOAT, NUMBER, "
                f"SIGMAS or a list of them."
            ) from None
    if decimals < 0:
        return str(number)
    return f"{number:.{decimals}f}"


class NumberListToText(io.ComfyNode):
    """Join a list of numbers into one comma-separated line of text."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASNumberListToText",
            display_name="Number List to Text",
            search_aliases=[
                "WASNumberListToText",
                "Number List to Text",
                "number list to string",
                "float list to string",
                "list to text",
                "join numbers",
                "comma separated",
                "sigmas to text",
            ],
            category="WAS Suite/Number/Operations",
            description=(
                "Write a list of numbers out as one line of text, separated by commas and "
                "without brackets, ready to type into a widget that takes a list. Takes "
                "whole numbers, decimals, NUMBER, sigmas, a LIST or a list wire."
            ),
            is_input_list=True,
            inputs=[
                io.MultiType.Input(
                    "values",
                    [io.Float, io.Int, NUMBER, LIST, io.Sigmas, io.Boolean],
                    tooltip=(
                        "The numbers to write out, in order: one value, a list of them, or "
                        "sigmas. A switch is written as 1 or 0."
                    ),
                ),
                io.Int.Input(
                    "decimals",
                    default=-1,
                    min=-1,
                    max=MAX_DECIMALS,
                    step=1,
                    tooltip=(
                        "Decimal places each value is written to: `-1` = default, as it "
                        "arrives; `0` = whole numbers; `4` = 0.9730."
                    ),
                ),
                io.String.Input(
                    "separator",
                    default=", ",
                    tooltip="The text between values: `, ` = default; `,` = no space; `\\n` = one to a line.",
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="text",
                    tooltip="The values on one line, such as `1.0, 0.973, 0.923, 0.8`.",
                ),
            ],
        )

    @classmethod
    def execute(cls, values=None, decimals=(-1,), separator=(", ",)) -> io.NodeOutput:
        """Join the values into one line.

        Args:
            values: Everything that arrived on the values socket, as a list.
            decimals: Decimal places, as a one-item list.
            separator: The text between values, as a one-item list.

        Returns:
            The line of text.

        Raises:
            ValueError: An entry is not a number, or there are no values.
        """
        numbers: list = []
        _flatten(values, numbers)
        if not numbers:
            raise ValueError(
                f"{NAME} received no values. The node wired into values produced an empty "
                f"list, so that node is where to look."
            )
        places = max(-1, min(MAX_DECIMALS, int((decimals or [-1])[0])))
        between = str((separator or [", "])[0]).replace("\\n", "\n")
        return io.NodeOutput(between.join(_written(value, places) for value in numbers))
