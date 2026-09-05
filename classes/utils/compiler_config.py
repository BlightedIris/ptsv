from dataclasses import dataclass
from yamale import make_data
from pathlib import Path
from logging import getLogger
import typing

logger = getLogger(__name__)


@dataclass
class CompilerConfig:
    export_dir: Path | str = None
    config_yaml: Path | str = None
    network_name: str = str()
    modules_folder: Path | str = None

    def __post_init__(self):
        if self.config_yaml:
            self.configure_from_yaml()
        else:
            bad_args = []
            for property in self.__dataclass_fields__:
                if property == "config_yaml":
                    continue
                elif not getattr(self, property):
                    bad_args.append(property)
            if bad_args:
                logger.error(f"Bad args: {bad_args}")

            raise TypeError(
                f"CompilerConfig.__init__() missing {len(bad_args)} required positional arguments: "
                + ", ".join(bad_args)
            )

    def configure_from_yaml(self):
        if not self.config_yaml:
            return FileNotFoundError(
                "YAML configuration not provided. `self.config_yaml=None`."
            )
        data = make_data(path=Path(self.config_yaml))[0][0]
        bad_props = []
        hints = typing.get_type_hints(type(self))
        for property in self.__dataclass_fields__:
            if property == "config_yaml":
                continue
            try:
                # order is important here: if the property is set in the constructor succesfully
                # we don't need to check it here.
                if getattr(self, property):
                    continue
                elif isinstance(data[property], hints.get(property)):
                    logger.debug(f"Setting {property} to {data[property]}.")
                    setattr(self, property, data[property])
                else:
                    bad_props.append(property)
            except KeyError:
                bad_props.append(property)
        if bad_props:
            logger.error("Some properties were not correctly provided:")
            for property in bad_props:
                logger.error(f"- {property}:")

                logger.error(f"  EXPECTED: {hints.get(property)}")
                logger.error(f"  RECEIVED: {data.get(property)}")
            raise AttributeError
