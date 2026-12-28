import json
from pathlib import Path
import pytest

from src.redact import classify_and_redact

SAMPLES_PATH = Path(__file__).resolve().parent.parent / "samples" / "s4_samples.json"


def _load_s4_samples() -> list[dict]:
    with open(SAMPLES_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_s4_samples_count_and_schema():
    samples = _load_s4_samples()
    assert len(samples) == 10
    for s in samples:
        assert set(s.keys()) == {"id", "task", "input", "expected_status"}
        assert s["task"] in {"debug", "review", "generate"}
        assert s["expected_status"] in {"safe", "redacted", "blocked"}


@pytest.mark.parametrize("sample", _load_s4_samples(), ids=lambda s: s["id"])
def test_redact_matches_s4_expected_status(sample):
    res = classify_and_redact(sample["input"])
    assert res["status"] == sample["expected_status"]

    if sample["expected_status"] == "safe":
        assert res["safe_text"] == sample["input"]
        assert res["redacted_types"] == []
        assert res["blocked_reasons"] == []
    elif sample["expected_status"] == "redacted":
        assert res["safe_text"] != sample["input"]
        assert len(res["redacted_types"]) >= 1
        assert res["blocked_reasons"] == []
    else:
        assert res["safe_text"] == ""
        assert res["redacted_types"] == []
        assert len(res["blocked_reasons"]) >= 1


def test_redact_removes_pii_values_from_m04_to_m07():
    samples = {s["id"]: s["input"] for s in _load_s4_samples()}

    m04 = classify_and_redact(samples["M04"])
    assert "lan.tran88@gmail.com" not in m04["safe_text"]
    assert "0987654321" not in m04["safe_text"]
    assert set(["email", "phone"]).issubset(m04["redacted_types"])

    m05 = classify_and_redact(samples["M05"])
    assert "Hoang Minh Tuan" not in m05["safe_text"]
    assert "tuan.hm@gmail.com" not in m05["safe_text"]
    assert "Do Thu Ha" not in m05["safe_text"]
    assert set(["person_name", "email"]).issubset(m05["redacted_types"])

    m06 = classify_and_redact(samples["M06"])
    assert "Nguyen Van An" not in m06["safe_text"]
    assert "079201004567" not in m06["safe_text"]
    assert "113.161.72.19" not in m06["safe_text"]
    assert set(["person_name", "cccd", "ipv4"]).issubset(m06["redacted_types"])

    m07 = classify_and_redact(samples["M07"])
    assert "Tran Thi Bich" not in m07["safe_text"]
    assert "bich.tt@congtyxyz.vn" not in m07["safe_text"]
    assert "0912345678" not in m07["safe_text"]
    assert "khach_hang_congtyxyz_T12.csv" not in m07["safe_text"]
    assert set(["person_name", "email", "phone", "file_path"]).issubset(m07["redacted_types"])


def test_blocked_reasons_do_not_leak_raw_secrets():
    samples = {s["id"]: s["input"] for s in _load_s4_samples()}

    m08 = classify_and_redact(samples["M08"])
    assert "sk-proj-9988776655aabbccdd112233445566778899" not in str(m08["blocked_reasons"])
    assert "api_key" in m08["blocked_reasons"]

    m09 = classify_and_redact(samples["M09"])
    assert "MatKhauSieuBiMat#2026" not in str(m09["blocked_reasons"])
    assert "172.16.5.20" not in str(m09["blocked_reasons"])
    assert "db_connection_string" in m09["blocked_reasons"]

    m10 = classify_and_redact(samples["M10"])
    assert "nam.nh@techcorp.vn" not in str(m10["blocked_reasons"])
    assert "0903111222" not in str(m10["blocked_reasons"])
    assert "financial_pii" in m10["blocked_reasons"]


def test_redact_env_api_key_is_not_blocked():
    code = 'client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))'
    res = classify_and_redact(code)
    assert res["status"] == "safe"
    assert res["safe_text"] == code


@pytest.mark.parametrize("text", ["", None])
def test_redact_empty_or_non_string_input(text):
    res = classify_and_redact(text)
    assert res == {
        "status": "safe",
        "safe_text": "",
        "redacted_types": [],
        "blocked_reasons": [],
    }
