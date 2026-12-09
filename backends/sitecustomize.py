"""Scoped import hook; active only in explicitly launched repaired workers."""

import sys, importlib.abc, importlib.machinery


class MergeLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        method = getattr(self.loader, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        from embedding_merge import install

        install(module)


class MergeFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm.model_executor.models.utils":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = MergeLoader(spec.loader)
        return spec


sys.meta_path.insert(0, MergeFinder())


# Scoped identity-only compatibility: keep CUDA UUID visibility untouched,
# translate that UUID to NVML index only for vLLM's physical-device metadata.
def _uuid_visible_to_nvml(visible, logical, table):
    parts = visible.split(",")
    assert 0 <= logical < len(parts)
    key = parts[logical].strip()
    assert key.startswith("GPU-") and key in table
    return table[key]


class UUIDPlatformLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        fn = getattr(self.loader, "create_module", None)
        return fn(spec) if fn else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        import os, subprocess

        original = module.Platform.__dict__["device_id_to_physical_device_id"].__func__
        tables = {}

        def mapped(cls, device_id):
            visible = os.environ.get(cls.device_control_env_var or "", "")
            if not visible.startswith("GPU-"):
                return original(cls, device_id)
            if visible not in tables:
                rows = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
                ).splitlines()
                table = {
                    uuid.strip(): int(index.strip())
                    for index, uuid in (line.split(",") for line in rows)
                }
                assert len(table) == len(rows)
                tables[visible] = table
            return _uuid_visible_to_nvml(visible, device_id, tables[visible])

        module.Platform.device_id_to_physical_device_id = classmethod(mapped)


class UUIDPlatformFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm.platforms.interface":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = UUIDPlatformLoader(spec.loader)
        return spec


sys.meta_path.insert(0, UUIDPlatformFinder())
