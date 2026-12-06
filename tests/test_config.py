"""Where runsim looks for data and writes, in a checkout and when it is installed.

``REPO_ROOT`` is the directory above the ``runsim`` package. In a checkout that is the repository;
in an installed copy it is ``site-packages``, where nothing should be written or looked for."""

from pathlib import Path

import pytest

from runsim import config


@pytest.fixture(autouse=True)
def _no_overrides(monkeypatch):
    for name in ("RUNSIM_DATASETS_DIR", "RUNSIM_OUTPUT_DIR", "RUNSIM_JOBS_DIR", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "runsim").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'runsim'\n")
    monkeypatch.setattr(config, "REPO_ROOT", root)
    return root


@pytest.fixture
def installed(tmp_path, monkeypatch):
    site = tmp_path / "venv" / "lib" / "site-packages"
    (site / "runsim").mkdir(parents=True)
    monkeypatch.setattr(config, "REPO_ROOT", site)
    home = tmp_path / "data-home"
    monkeypatch.setenv("XDG_DATA_HOME", str(home))
    monkeypatch.setattr(config, "_user_data_dir", lambda: home / "runsim")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return site


def test_a_checkout_is_told_from_an_installed_copy(checkout):
    assert config.in_checkout()


def test_an_installed_copy_is_not_a_checkout(installed):
    assert not config.in_checkout()


def test_a_checkout_keeps_its_defaults(checkout):
    assert config.default_output_dir() == (checkout / "output").resolve()
    assert config.default_datasets_dir() == (checkout.parent / "datasets").resolve()
    assert config.default_jobs_dir() == (checkout / "output" / "jobs").resolve()


def test_an_installed_copy_writes_to_the_working_directory_not_site_packages(installed):
    output = config.default_output_dir()

    assert output == (Path.cwd() / "runsim-output").resolve()
    assert installed not in output.parents


def test_an_installed_copy_keeps_datasets_and_jobs_in_the_user_data_directory(installed):
    data = config._user_data_dir()

    assert config.default_datasets_dir() == data / "datasets"
    assert config.default_jobs_dir() == data / "jobs"
    assert installed not in config.default_datasets_dir().parents


def test_the_environment_still_wins_when_installed(installed, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNSIM_OUTPUT_DIR", str(tmp_path / "o"))
    monkeypatch.setenv("RUNSIM_DATASETS_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("RUNSIM_JOBS_DIR", str(tmp_path / "j"))

    assert config.default_output_dir() == (tmp_path / "o").resolve()
    assert config.default_datasets_dir() == (tmp_path / "d").resolve()
    assert config.default_jobs_dir() == (tmp_path / "j").resolve()


def test_jobs_follow_an_output_directory_that_was_set(installed, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNSIM_OUTPUT_DIR", str(tmp_path / "o"))

    assert config.default_jobs_dir() == (tmp_path / "o" / "jobs").resolve()


def test_the_user_data_directory_is_absolute_and_named_for_runsim():
    assert config._user_data_dir().is_absolute()
    assert config._user_data_dir().name.lower() == "runsim"


def test_an_installed_copy_does_not_look_for_a_flow_binary_in_site_packages(
    installed, monkeypatch
):
    from runsim.simulators import opm

    searched: list[Path] = []
    monkeypatch.setattr(opm, "find_in_paths", lambda *paths: searched.extend(paths))
    monkeypatch.setattr(opm, "find_on_path", lambda name: None)

    opm.OPMFlow(mode="native").executable

    assert searched, "nothing at all was searched"
    assert not [p for p in searched if installed in Path(p).parents or Path(p) == installed]


def test_a_checkout_still_looks_for_its_own_venv_flow(checkout, monkeypatch):
    from runsim.simulators import opm

    searched: list[Path] = []
    monkeypatch.setattr(opm, "find_in_paths", lambda *paths: searched.extend(paths))
    monkeypatch.setattr(opm, "find_on_path", lambda name: None)

    opm.OPMFlow(mode="native").executable

    assert checkout / ".venv" / "bin" / "flow" in [Path(p) for p in searched]


def test_an_installed_copy_does_not_ask_git_about_site_packages(installed):
    from runsim.io.provenance import REPO_STATE

    state = REPO_STATE()

    assert state["commit"] is None
