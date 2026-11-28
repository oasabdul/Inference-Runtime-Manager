from __future__ import annotations

from inference_runtime_manager.infrastructure.redaction import redact, redact_lines


def test_huggingface_token_is_redacted() -> None:
    token = "hf_" + "a" * 30
    assert token not in redact(f"using {token} for download")
    assert "hf_***" in redact(f"using {token} for download")


def test_openai_style_key_is_redacted() -> None:
    token = "sk-" + "b" * 30
    result = redact(f"Authorization: Bearer {token}")
    assert token not in result


def test_bearer_header_is_redacted() -> None:
    result = redact("Authorization: Bearer abcdefghijklmnop")
    assert "abcdefghijklmnop" not in result
    assert "***" in result


def test_key_value_secrets_are_redacted() -> None:
    for text in (
        "HF_TOKEN=secretvalue",
        "api_key: secretvalue",
        'password="secretvalue"',
        "--api-key=secretvalue",
    ):
        result = redact(text)
        assert "secretvalue" not in result, result
        assert "***" in result


def test_basic_auth_in_url_is_redacted() -> None:
    result = redact("registry://user:supersecret@example.invalid/repo")
    assert "supersecret" not in result
    assert "***" in result


def test_aws_and_github_tokens_are_redacted() -> None:
    for token in (
        "AKIA" + "A" * 16,
        "ghp_" + "c" * 30,
        "github_pat_" + "d" * 30,
    ):
        assert token not in redact(f"token {token}")


def test_redact_lines_is_lazy() -> None:
    lines = ["hello", "hf_" + "e" * 30, "world"]
    result = list(redact_lines(iter(lines)))
    assert result[0] == "hello"
    assert "e" * 30 not in result[1]
    assert result[2] == "world"


def test_normal_text_is_unchanged() -> None:
    text = "engine started on port 8000; token_count=1234; tokenizer loaded"
    assert redact(text) == text
