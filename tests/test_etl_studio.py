from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.etl_studio import ETLCodeGenerator, create_app, execute_clean_df_isolated

ROOT = Path(__file__).resolve().parents[1]


def test_studio_example_repairs_cast_and_downloads_csv(tmp_path) -> None:
    with TestClient(create_app(ETLCodeGenerator(), work_dir=str(tmp_path))) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "Auto-ETL Studio" in home.text
        info = client.get("/api/samples").json()
        assert info["model"] == "fixed templates"
        example = info["samples"][0]
        assert example["id"] == "example_beers"
        response = client.post(
            "/api/clean",
            json={
                "sample_id": example["id"],
                "instruction": example["default_spec"],
                "max_turns": 2,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] and data["repaired"] and data["turns_used"] == 2
        first, second = data["turns"]
        assert first["crashed"] and "At line" in first["feedback"] and "5%" in first["feedback"]
        assert second["ok"]
        assert data["before"]["rows"] == 5 and data["after"]["rows"] == 4
        download = client.get(data["download_url"])
        assert download.status_code == 200
        cleaned = pd.read_csv(io.BytesIO(download.content))
        assert cleaned["id"].tolist() == [101, 102, 103, 104]
        assert cleaned["ounces"].tolist() == [12, 16, 12, 8]
        assert cleaned["abv"].tolist() == [0.05, 0.062, 0.045, 0.04]
        assert cleaned["ibu"].isna().sum() == 2


def test_studio_removes_upload_and_normalizes_missing_values(tmp_path) -> None:
    with TestClient(create_app(ETLCodeGenerator(), work_dir=str(tmp_path))) as client:
        response = client.post(
            "/api/clean",
            json={
                "csv_text": "city , amount\r\n  NYC , 100 \r\n  NYC , 100 \r\n N/A , 200\r\n",
                "instruction": "Normalize whitespace, nulls, and drop duplicates.",
            },
        )
        assert response.status_code == 200
        result = response.json()
        assert result["ok"] and result["turns_used"] == 1
        assert result["before"]["rows"] == 3
        assert result["after"]["rows"] == 2
        assert result["after"]["nulls"] == 1
        assert result["after"]["preview_rows"][0]["city"] == "NYC"
        assert result["after"]["preview_rows"][1]["city"] == "NaN"
        assert list(tmp_path.iterdir()) == list(tmp_path.glob("*_clean.csv"))


def test_studio_rejects_malformed_requests(tmp_path) -> None:
    with TestClient(create_app(ETLCodeGenerator(), work_dir=str(tmp_path))) as client:
        body = {"instruction": "Clean", "sample_id": "example_beers"}
        for invalid in (
            {"max_turns": "many"},
            {"max_turns": 0},
            {"instruction": None},
            {"sample_id": "missing"},
            {"csv_text": 'value\n"unfinished\n'},
        ):
            assert client.post("/api/clean", json=body | invalid).status_code == 400
        assert client.get("/api/download/missing").status_code == 404
        assert not list(tmp_path.iterdir())


def test_studio_preserves_source_and_previous_output(tmp_path) -> None:
    source = tmp_path / "dirty.csv"
    output = tmp_path / "clean.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    output.write_text("previous result", encoding="utf-8")
    with pytest.raises(ValueError, match="different output path"):
        execute_clean_df_isolated("def clean_df(df): return df", str(source), str(source))
    result = execute_clean_df_isolated("def clean_df(df): return df[['a', 'a']]", str(source), str(output))
    assert not result["ok"] and "unique column names" in result["feedback"]
    assert output.read_text(encoding="utf-8") == "previous result"


def test_studio_cli_runs_outside_source_directory(tmp_path) -> None:
    target = tmp_path / "export" / "clean.csv"
    command = [
        sys.executable,
        str(ROOT / "app" / "etl_studio.py"),
        "clean",
        "--input",
        str(ROOT / "examples" / "beers.csv"),
        "--output",
        str(target),
        "--spec",
        "Clean ounces and abv",
        "--backend",
        "demo",
    ]
    first = subprocess.run(
        command + ["--max-turns", "1"], check=False, cwd=tmp_path, capture_output=True, text=True
    )
    assert first.returncode == 1 and "ValueError" in json.loads(first.stdout)["feedback"]
    assert not target.exists()
    second = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    result = json.loads(second.stdout)
    assert result["backend"] == "demo" and result["repaired"]
    assert result["after"] == {"rows": 4, "cols": 6, "nulls": 2, "dups": 0}
    assert len(pd.read_csv(target)) == 4


def test_studio_refuses_missing_or_ignored_adapter(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="LoRA checkpoint not found"):
        ETLCodeGenerator(backend="local-hf", lora_path=str(tmp_path / "missing.pt"))
    with pytest.raises(ValueError, match="local-hf"):
        ETLCodeGenerator(backend="demo", lora_path="adapter")


def test_studio_routes_base_and_checkpoint_loads(tmp_path, monkeypatch) -> None:
    from autoetl_rl import model_utils

    base_model = Mock()
    adapter_model = Mock()
    base_loader = Mock(return_value=(base_model, Mock()))
    adapter_loader = Mock(return_value=(adapter_model, Mock()))
    apply_weights = Mock()
    monkeypatch.setattr(model_utils, "load_base_causal_lm", base_loader)
    monkeypatch.setattr(model_utils, "load_lora_causal_lm", adapter_loader)
    monkeypatch.setattr(model_utils, "load_lora_checkpoint", apply_weights)

    base = ETLCodeGenerator(backend="local-hf")
    base._ensure_hf_loaded()
    base._ensure_hf_loaded()
    base_loader.assert_called_once()
    adapter_loader.assert_not_called()
    apply_weights.assert_not_called()
    base_model.eval.assert_called_once()

    checkpoint = tmp_path / "adapter.pt"
    checkpoint.touch()
    adapted = ETLCodeGenerator(backend="local-hf", lora_path=str(checkpoint))
    adapted._ensure_hf_loaded()
    adapter_loader.assert_called_once()
    apply_weights.assert_called_once_with(
        adapter_model, str(checkpoint), adapter_loader.call_args.kwargs["device"]
    )
    adapter_model.eval.assert_called_once()


def test_api_repair_receives_execution_feedback_but_only_preview_in_first_prompt(
    tmp_path, monkeypatch
) -> None:
    """Use canned API responses and run both candidates through the real worker."""
    generator = ETLCodeGenerator(backend="openai-compat", api_base="http://localhost/v1", api_key="test")
    messages = []
    replies = iter(
        [
            "def clean_df(df): return df.astype(int)",
            "def clean_df(df): return df.assign(price=pd.to_numeric(df.price, errors='coerce'))",
        ]
    )

    def fake_api(request, timeout):
        assert request.full_url == "http://localhost/v1/chat/completions"
        messages.append(json.loads(request.data)["messages"])
        payload = {"choices": [{"message": {"content": next(replies)}}]}
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_api)
    with TestClient(create_app(generator, work_dir=str(tmp_path))) as client:
        response = client.post(
            "/api/clean",
            json={"csv_text": "price\n" + "10\n" * 8 + "unknown\n", "instruction": "Parse prices."},
        )
        data = response.json()
        assert data["repaired"] and data["after"]["nulls"] == 1
        first, repaired = messages
        assert "unknown" not in first[1]["content"]
        assert [message["role"] for message in repaired] == ["system", "user", "assistant", "user"]
        assert "astype(int)" in repaired[-2]["content"]
        assert "ValueError" in repaired[-1]["content"] and "unknown" in repaired[-1]["content"]
