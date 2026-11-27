"""YAML run configs with one level of inheritance per file and command-line overrides."""
import copy
import os

import yaml


def _merge(base, changes, where):
    """Copy of base with changes applied. A key that base lacks is an error (typo guard)."""
    out = copy.deepcopy(base)
    for key, value in changes.items():
        path = f'{where}{key}'
        if key not in base:
            raise KeyError(f'unknown config key: {path}')
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f'config key {path} must be a section')
            out[key] = _merge(base[key], value, f'{path}.')
        else:
            out[key] = value
    return out


def _read(path):
    with open(path, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    parent = config.pop('inherit', None)
    if parent is None:
        return config
    return _merge(_read(os.path.join(os.path.dirname(path), parent)), config, '')


def load_config(path, overrides=()):
    """overrides: strings 'section.key=value', the value parsed as YAML."""
    config = _read(path)
    for item in overrides:
        key, separator, text = item.partition('=')
        if not separator:
            raise ValueError(f'override must look like section.key=value, not {item!r}')
        change = yaml.safe_load(text)
        for part in reversed(key.split('.')):
            change = {part: change}
        config = _merge(config, change, '')
    return config
