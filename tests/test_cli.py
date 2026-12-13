import json

from thetalab.cli import main


def test_backtest_cli(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["backtest", "--days", "120", "--leverage", "3", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Total return" in text and "Sharpe" in text
    assert len(json.loads(out.read_text())["equity_curve"]) == 120


def test_backtest_cli_config_file(tmp_path, capsys):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"data": {"days": 90}, "strategy": {"kind": "wheel"}}))
    assert main(["backtest", "--config", str(cfg)]) == 0
    assert "strategy=wheel" in capsys.readouterr().out


def test_cli_reports_validation_errors(capsys):
    assert main(["backtest", "--put-delta", "5"]) == 2
    assert "error" in capsys.readouterr().err


def test_price_cli(capsys):
    assert main(["price", "put", "--spot", "50", "--strike", "45", "--dte", "30", "--iv", "0.6"]) == 0
    assert "delta" in capsys.readouterr().out
