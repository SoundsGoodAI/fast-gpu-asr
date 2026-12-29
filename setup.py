#!/usr/bin/env python3
# Copyright SoundsGoodAI 2026 - Daniil Kulko

"""Validate and tag wheels containing native TensorRT plugins."""

from pathlib import Path
from runpy import run_path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.sdist import sdist
from setuptools.errors import FileError

PLUGIN_DIR = Path(__file__).parent / "src" / "fast_gpu_asr" / "tensorrt_plugins"
PLUGIN_MANIFEST = run_path(str(PLUGIN_DIR / "constants.py"))
PLUGIN_SUFFIX = PLUGIN_MANIFEST["PLUGIN_SUFFIX"]


class BinaryDistribution(Distribution):
    """Distribution metadata for packaged TensorRT shared libraries."""

    def has_ext_modules(self) -> bool:
        """Report that the distribution contains platform-specific code.

        Returns
        -------
        bool
            Always ``True`` so setuptools marks the wheel as non-pure.
        """

        return True


class BinaryWheel(bdist_wheel):
    """Wheel builder for Python-ABI-independent TensorRT plugin binaries."""

    plugin_dir = PLUGIN_DIR
    plugin_names = {
        Path(source_name).stem for source_name, _ in PLUGIN_MANIFEST["PLUGIN_BUILDS"]
    }

    def run(self) -> None:
        """Validate native-plugin names and file properties before building.

        Raises
        ------
        FileError
            Raised when plugin artifacts do not match the build manifest, are
            not regular non-symlink files, or are empty.
        """

        sources = tuple(self.plugin_dir.glob("*.cu"))
        libraries = tuple(self.plugin_dir.glob(f"*{PLUGIN_SUFFIX}"))
        invalid_artifacts = sorted(
            path.name
            for path in (*sources, *libraries)
            if not path.is_file() or path.is_symlink()
        )
        if invalid_artifacts:
            raise FileError(
                "TensorRT plugin artifacts must be regular, non-symlink files: "
                f"{invalid_artifacts}."
            )

        source_names = {path.stem for path in sources}
        library_names = {path.stem for path in libraries}
        if source_names != self.plugin_names or library_names != self.plugin_names:
            raise FileError(
                "TensorRT plugin artifacts do not match the build manifest: "
                f"expected={sorted(self.plugin_names)}, "
                f"sources={sorted(source_names)}, libraries={sorted(library_names)}."
            )

        empty_artifacts = sorted(
            path.name for path in (*sources, *libraries) if path.stat().st_size == 0
        )
        if empty_artifacts:
            raise FileError(
                f"TensorRT plugin artifacts must not be empty: {empty_artifacts}."
            )

        super().run()

    def get_tag(self) -> tuple[str, str, str]:
        """Return the compatibility tag for the current native platform.

        Returns
        -------
        tuple[str, str, str]
            Python, ABI, and platform tags for a Python 3 wheel whose native
            plugins do not use the Python C API.
        """

        _, _, platform_tag = super().get_tag()
        return "py3", "none", platform_tag


class UnsupportedSourceDistribution(sdist):
    """Reject nonportable source distributions for this binary package."""

    def run(self) -> None:
        """Explain that releases must use the native wheel build pipeline.

        Raises
        ------
        FileError
            Always raised because source distributions are unsupported; use the
            native wheel build pipeline.
        """

        raise FileError(
            "fast-gpu-asr does not support source distributions; build a native "
            "wheel as described in the README."
        )


setup(
    cmdclass={"bdist_wheel": BinaryWheel, "sdist": UnsupportedSourceDistribution},
    # The same checkout may be used from Windows and WSL.
    exclude_package_data={
        "fast_gpu_asr.tensorrt_plugins": [
            "*.so" if PLUGIN_SUFFIX == ".dll" else "*.dll"
        ]
    },
    distclass=BinaryDistribution,
)
