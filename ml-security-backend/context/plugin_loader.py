import importlib
import os
import pkgutil
import inspect
from interfaces.AbstractAttack import AbstractAttack
from interfaces.AbstractDataset import AbstractDataset
from interfaces.AbstractDefense import AbstractDefense
from interfaces.AbstractMetric import AbstractMetric
from interfaces.AbstractModel import AbstractModel
from context import registry

VALID_APP_MODES = {"text", "image", "all"}


def get_app_mode():
    app_mode = os.getenv("APP_MODE", "text").strip().lower()
    if app_mode not in VALID_APP_MODES:
        raise ValueError(
            f"Invalid APP_MODE '{app_mode}'. Expected one of: {sorted(VALID_APP_MODES)}"
        )
    return app_mode


def _should_skip_module(full_module_name, app_mode):
    parts = full_module_name.split(".")
    if app_mode == "text" and "image" in parts:
        return True
    if app_mode == "image" and "text" in parts:
        return True
    return False


def _iter_plugin_modules(package, app_mode):
    package_prefix = package.__name__ + "."
    for module_info in pkgutil.iter_modules(package.__path__, package_prefix):
        full_module_name = module_info.name
        if _should_skip_module(full_module_name, app_mode):
            continue

        module = importlib.import_module(full_module_name)
        yield module

        if module_info.ispkg and hasattr(module, "__path__"):
            yield from _iter_plugin_modules(module, app_mode)


def load_plugins(package, app_mode=None):
    if app_mode is None:
        app_mode = get_app_mode()
    else:
        app_mode = app_mode.strip().lower()
        if app_mode not in VALID_APP_MODES:
            raise ValueError(
                f"Invalid APP_MODE '{app_mode}'. Expected one of: {sorted(VALID_APP_MODES)}"
            )

    for module in _iter_plugin_modules(package, app_mode):
        for name, obj in inspect.getmembers(module, inspect.isclass):

            if inspect.isabstract(obj):
                continue

            if issubclass(obj, AbstractAttack):
                registry.register_attack(name, obj)
            elif issubclass(obj, AbstractDataset):
                registry.register_dataset(name, obj)
            elif issubclass(obj, AbstractDefense):
                registry.register_defense(name, obj)
            elif issubclass(obj, AbstractModel):
                registry.register_model(name, obj)
            elif issubclass(obj, AbstractMetric):
                registry.register_metric(name, obj)