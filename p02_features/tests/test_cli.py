"""Every subcommand parses, and the ones the deck uses run end to end."""
import pytest

from p02_features import __main__ as cli
from p02_features import datasets, demo, plots, run_fsdd, run_machine


@pytest.fixture(autouse=True)
def separate_outputs(monkeypatch, tmp_path):
    """The deck quotes the files in outputs/, so a test run must never rewrite them."""
    for module in (cli, plots, run_fsdd, run_machine):
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(demo, "DEMO_DIR", tmp_path / "demo")


def test_every_deck_command_parses():
    parser = cli.build_parser()
    for argv in cli.ALL_RUNS.values():
        assert parser.parse_args(argv).command == argv[0]


def test_front_end_commands_run(capsys):
    if not datasets.LIBRISPEECH_DIR.exists():
        pytest.skip("LibriSpeech dev-clean is not in ./data")
    for argv in (["filterbank"], ["mfcc"], ["whisper", "--clips", "1", "--inject", "keep-last-frame"]):
        assert cli.main(argv) == 0
    printed = capsys.readouterr().out
    assert "max diff vs librosa" in printed and "NO" in printed


def test_wrong_rate_hurts_digits(fsdd, capsys):
    assert cli.main(["digits", "--inject", "wrong-rate"]) == 0
    broken = float(capsys.readouterr().out.split("chance")[0].split()[-2])
    assert cli.main(["digits", "--split", "official", "--inject", "gain"]) == 0
    assert broken < 60.0


def test_demo_runs_without_sound(fans, capsys):
    assert cli.main(["demo", "--no-play", "--no-pause"]) == 0
    printed = capsys.readouterr().out
    assert "STEP 8 of 8" in printed and "threshold" in printed


def test_missing_data_is_explained(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("p02_features.store.STORE_DIR", tmp_path)
    assert cli.main(["machine"]) == 1
    assert "store build --set machine" in capsys.readouterr().err


def test_your_own_file_uses_the_chosen_scaling(fsdd, capsys):
    clip = datasets.FSDD_DIR / "7_jackson_0.wav"
    assert cli.main(["digits", "--scale", "zscore", "--input", str(clip)]) == 0
    assert "sounds most like digit" in (printed := capsys.readouterr().out)
    assert "7 (cosine, CMVN none, scale zscore)" in printed
