import re
from dataclasses import dataclass, replace
from json import dumps
from logging import getLogger
from pathlib import Path

from deepdiff import DeepDiff

logger = getLogger(__name__)

PARAM_RE = re.compile(
    r"parameter\s+"
    r"(?P<type>int|integer|longint|shortint|byte|bit|logic|reg|real)?\s*"
    r"(?P<size>(?:signed|unsigned)?(?:\s*\[[^\]]*\])*)\s*"
    r"(?P<name>\w+)"
    r"(?:\s+(?P<unpacked_size>\[[^\]]*\]))?\s*"
    r"(?:=\s*(?P<value>[^,;\)\s]+))?"
    r"\s*[,;)]?",
    re.MULTILINE,
)


IO_RE = re.compile(
    r"(?P<io_type>input|output|inout)\s+"
    r"(?P<size>(?:\w+)(?:\s+(?:signed|unsigned))?(?:\s*\[[^\]]*\])*)\s+"
    r"(?P<name>\w+)"
    r"(?:\s+(?P<unpacked_size>\[[^\]]*\]))?"
    r"\s*[,;]?",
    re.MULTILINE,
)


@dataclass
class SvParameter:
    type: str
    name: str
    size: str = ""
    unpacked_size: str = ""
    value: str | int = ""

    def assemble(self):
        return f"parameter {self.type}{' ' + self.size if self.size else ''} {self.name}{' ' + self.unpacked_size if self.unpacked_size else ''} = {self.value!s}"

    def match(self):
        return f".{self.name}({self.value if self.value else self.name})"


@dataclass
class SvParameters:
    type: list[str] | str = ""
    name: list[str] | str = ""
    size: list[str] | str = ""
    unpacked_size: list[str] | str = ""
    value: list[str] | str = ""

    def parse(self):
        params: list[SvParameter] = []
        count = max(
            [
                len(getattr(self, param))
                for param in self.__dataclass_fields__
                if isinstance(getattr(self, param), list)
            ]
        )
        for i in range(count):
            params.append(
                SvParameter(
                    type=self.type[i] if isinstance(self.type, list) else self.type,
                    name=self.name[i] if isinstance(self.name, list) else self.name,
                    size=self.size[i] if isinstance(self.size, list) else self.size,
                    unpacked_size=self.unpacked_size[i]
                    if isinstance(self.unpacked_size, list)
                    else self.unpacked_size,
                    value=self.value[i] if isinstance(self.value, list) else self.value,
                )
            )
        return params


@dataclass
class SvIO:
    io_type: str = ""
    name: str = ""
    size: str = ""
    unpacked_size: str = ""
    value: str = ""

    def assemble(self):
        return f"{self.io_type} {self.size} {self.name}{' ' + self.unpacked_size if self.unpacked_size else ''}"

    def match(self):
        return f".{self.name}({self.value if self.value else self.name})"


@dataclass
class SvInput(SvIO):
    io_type: str = "input"


@dataclass
class SvOutput(SvIO):
    io_type: str = "output"


def _squash(text) -> str:
    """Collapse runs of whitespace, so layout is not part of the comparison.

    The formatter aligns port declarations by padding inside the brackets -
    `logic [       POTENTIAL_DEPTH-1:0]` - which is the same declaration as
    `logic [POTENTIAL_DEPTH-1:0]`. Comparing the raw strings meant that
    formatting a file made every interface that referenced it stop matching,
    which is a real failure the CI pipeline hit: lint reformats, then the very
    next step cannot construct a Neuron.
    """
    squashed = re.sub(r"\s+", " ", str(text)).strip()
    # The alignment padding sits just inside the brackets, so collapsing runs
    # to a single space is not enough on its own.
    squashed = re.sub(r"\[\s+", "[", squashed)
    return re.sub(r"\s+\]", "]", squashed)


def _squash_all(items: list):
    """Whitespace-insensitive copies of a parameter or IO list, for diffing.

    `value` is squashed as well as the sizes, which also normalises its type:
    a default read out of a `.sv` file is always text, while one declared in
    Python is usually the int it means. Comparing those raw made
    `SvParameter(name="WIDTH", value=8)` fail against `parameter int WIDTH = 8`.
    """
    return [
        replace(
            item,
            size=_squash(item.size),
            unpacked_size=_squash(item.unpacked_size),
            value=_squash(item.value),
        )
        for item in items
    ]


class InterfaceMismatch(Exception):
    def __init__(self, expected_interface, actual_interface) -> None:
        msg = (
            "Python Interface doesn't match SV Interface.\n"
            "Check your Python code against your System Verilog."
        )
        print(f"EXPECTED: {dumps(expected_interface, indent=4, default=str)}")
        print(f"RECEIVED: {dumps(actual_interface, indent=4, default=str)}")
        super().__init__(msg)


@dataclass
class _Interface:
    name: str
    io: list[SvInput | SvOutput]
    params: list[SvParameter]
    sv: Path | None

    def read_file(self):
        sv_params: list[SvParameter] = []
        sv_io: list[SvIO] = []
        module_name: str = ""

        if self.sv:
            lines = Path(self.sv).read_text().splitlines()
            module_name = self.sv.stem
            for line in lines:
                if "parameter" in line:
                    for p in re.finditer(PARAM_RE, line):
                        sv_params.append(
                            SvParameter(
                                name=p.group("name") or "",
                                type=p.group("type") or "",
                                size=p.group("size").strip() if p.group("size") else "",
                                unpacked_size=p.group("unpacked_size") or "",
                                # PARAM_RE has always captured the default value
                                # and this dropped it, so `value` came back empty
                                # whatever the file said. Since SvParameter
                                # compares on `value` too, declaring the default
                                # you actually expect made the check fail - the
                                # only way to match was to leave it out.
                                value=p.group("value") or "",
                            )
                        )

                if "input" in line or "output" in line:
                    for io in re.finditer(IO_RE, line):
                        if io.group("io_type") == "input":
                            sv_io.append(
                                SvInput(
                                    size=io.group("size").strip()
                                    if io.group("size")
                                    else "",
                                    name=io.group("name") or "",
                                    unpacked_size=io.group("unpacked_size") or "",
                                )
                            )
                        else:
                            sv_io.append(
                                SvOutput(
                                    size=io.group("size").strip()
                                    if io.group("size")
                                    else "",
                                    name=io.group("name") or "",
                                    unpacked_size=io.group("unpacked_size") or "",
                                )
                            )

        return (module_name, sv_params, sv_io)

    def __post_init__(self):
        if self.sv:
            (name, params, io) = self.read_file()
            actual_interface = [
                self.name,
                _squash_all(self.params),
                _squash_all(self.io),
            ]
            expected_interface = [name, _squash_all(params), _squash_all(io)]
            diff = DeepDiff(actual_interface, expected_interface)
            if diff:
                print(dumps(diff, indent=4, default=str))
                raise InterfaceMismatch(expected_interface, actual_interface)
