"""Shared physical units, editable defaults and named numerical scope limits."""
import json
from importlib.resources import files

CONTRACT = json.loads(files(__package__).joinpath('model_contract.json').read_text(encoding='utf-8'))
UNITS = CONTRACT['units']
SCALE = CONTRACT['conversions']
LIMITS = CONTRACT['limits']
NUMERICS = CONTRACT['numerics']
INTERFACE_DEFAULTS = CONTRACT['defaults']['interface']
