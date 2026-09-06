from logging import getLogger
from pathlib import Path

# Imported from the modules that define them rather than from `ptsv`, because
# `ptsv/__init__.py` imports this one: going back through the package makes a
# cycle that only works if the two happen to be imported in the right order.
from ptsv.classes.utils.compiler_config import CompilerConfig
from ptsv.utils import load_model

logger = getLogger(__name__)


def main(model_path: Path, config: CompilerConfig):
    model = load_model(model_path)
    export_dir = Path(config.export_dir)
    model.generate_network(export_dir, config.network_name)
